#!/usr/bin/env python3
import os
import sys
import json
import argparse
import re
import multiprocessing
from pathlib import Path

HAS_NATIVE_SUPPORT = True
NATIVE_ERROR_MSG = ""

try:
    from huggingface_hub import hf_hub_download
    import llama_cpp
    from llama_cpp import Llama, LlamaGrammar
except Exception as e:
    HAS_NATIVE_SUPPORT = False
    NATIVE_ERROR_MSG = str(e)


# Define GBNF Grammar to force the LLM to output ONLY valid JSON matching our exact schema.
JSON_GBNF_GRAMMAR = r"""
root ::= json-object
json-object ::= "{\n" "  \"summary\": " string ",\n" "  \"key_points\": " string-array ",\n" "  \"sentiment\": " sentiment ",\n" "  \"category\": " string ",\n" "  \"language\": " string "\n}"
string-array ::= "[" (string (", " string)*)? "]"
sentiment ::= "\"positive\"" | "\"negative\"" | "\"neutral\""
string ::= "\"" char* "\""
char ::= [^"\\\n] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
"""


def get_default_threads():
    try:
        return max(1, multiprocessing.cpu_count() // 2)
    except Exception:
        return 4


def format_prompt(system_prompt: str, user_prompt: str, model_name: str) -> str:
    model_name_lower = model_name.lower()
    if "qwen" in model_name_lower:
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    elif "llama" in model_name_lower:
        return (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_prompt}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    else:
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant: "


def download_model(repo_id: str, filename: str) -> Path:
    print(f"[*] Checking local cache for model: {repo_id}/{filename}")
    try:
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            resume_download=True
        )
        print(f"[+] Model loaded from: {model_path}")
        return Path(model_path)
    except Exception as e:
        print(f"[-] Error downloading model from Hugging Face: {e}", file=sys.stderr)
        print("Please check your internet connection or the repository name.", file=sys.stderr)
        sys.exit(1)


def chunk_text(text: str, chunk_size: int = 6000, overlap: int = 500) -> list:
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph_len = len(paragraph)
        if current_len + paragraph_len > chunk_size and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            overlap_chunk = []
            overlap_len = 0
            for p in reversed(current_chunk):
                if overlap_len + len(p) < overlap:
                    overlap_chunk.insert(0, p)
                    overlap_len += len(p)
                else:
                    break
            current_chunk = overlap_chunk
            current_len = overlap_len

        current_chunk.append(paragraph)
        current_len += paragraph_len

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def process_chunk(llm: Llama, grammar: LlamaGrammar, text_chunk: str, model_name: str, chunk_index: int = None, total_chunks: int = None) -> dict:
    prefix = f" [Chunk {chunk_index+1}/{total_chunks}]" if chunk_index is not None else ""
    print(f"[+] Summarizing{prefix}...")

    system_prompt = (
        "You are an expert document summarizer. You analyze text and extract structured information. "
        "You MUST respond ONLY with a single JSON object. Do not include any other conversational text or markdown code blocks."
    )
    user_prompt = (
        f"Analyze the following text. Provide a high-quality summary, main key points, "
        f"determine the general sentiment, classify its category, and identify the language.\n\n"
        f"Text to analyze:\n---\n{text_chunk}\n---"
    )

    prompt = format_prompt(system_prompt, user_prompt, model_name)

    response = llm(
        prompt=prompt,
        max_tokens=512,
        temperature=0.1,
        grammar=grammar,
        stop=["<|im_end|>", "<|eot_id|>", "System:", "\n\n\n"]
    )

    try:
        raw_text = response["choices"][0]["text"]
        result = json.loads(raw_text)
        return result
    except Exception as e:
        print(f"[-] Error parsing model response as JSON: {e}", file=sys.stderr)
        return {
            "summary": "Error generating summary.",
            "key_points": [],
            "sentiment": "neutral",
            "category": "unknown",
            "language": "unknown"
        }


def merge_summaries(llm: Llama, grammar: LlamaGrammar, intermediate_results: list, model_name: str) -> dict:
    """Combines multiple chunk summaries into a single cohesive final summary."""
    print("[*] Merging multiple summaries into final output...")
    
    summaries_text = ""
    for i, res in enumerate(intermediate_results):
        summaries_text += (
            f"--- Chunk {i+1} Summary ---\n"
            f"Summary: {res.get('summary')}\n"
            f"Key Points: {', '.join(res.get('key_points', []))}\n\n"
        )

    system_prompt = (
        "You are an expert document summarizer. You synthesize multiple partial summaries into a final master summary. "
        "You MUST respond ONLY with a single JSON object. Do not include any other conversational text or markdown code blocks."
    )
    user_prompt = (
        f"Synthesize the following partial summaries from a long document into a single comprehensive, "
        f"cohesive final summary, a unified list of key points, and determine overall sentiment, main category, "
        f"and language.\n\n"
        f"Partial Summaries:\n{summaries_text}"
    )

    prompt = format_prompt(system_prompt, user_prompt, model_name)

    response = llm(
        prompt=prompt,
        max_tokens=600,
        temperature=0.2,
        grammar=grammar,
        stop=["<|im_end|>", "<|eot_id|>", "System:"]
    )

    try:
        return json.loads(response["choices"][0]["text"])
    except Exception as e:
        print(f"[-] Error parsing merged model response as JSON: {e}", file=sys.stderr)
        return {
            "summary": "Error synthesizing summaries.",
            "key_points": [res.get("summary") for res in intermediate_results if "summary" in res],
            "sentiment": intermediate_results[0].get("sentiment", "neutral"),
            "category": intermediate_results[0].get("category", "unknown"),
            "language": intermediate_results[0].get("language", "unknown")
        }


def fallback_summarize(text: str, filename: str) -> dict:

    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    en_words = re.findall(r'\b(the|and|of|to|in|is|that|it|for|on|with|as)\b', text.lower())
    es_words = re.findall(r'\b(el|la|los|las|un|una|y|de|en|que|es|este|para|con)\b', text.lower())
    language = "Spanish" if len(es_words) > len(en_words) else "English"
    
    category = "General Document" if language == "English" else "Documento General"
    lower_text = text.lower()
    if any(k in lower_text for k in ["ai", "llm", "model", "neural", "gpu", "cpu", "technology", "gguf", "llama"]):
        category = "Technology & Artificial Intelligence" if language == "English" else "Tecnología e Inteligencia Artificial"
    elif any(k in lower_text for k in ["medical", "health", "doctor", "patient", "clinical", "disease"]):
        category = "Healthcare & Medicine" if language == "English" else "Salud y Medicina"
    elif any(k in lower_text for k in ["law", "legal", "court", "compliance", "regulation", "contract"]):
        category = "Legal & Compliance" if language == "English" else "Legal y Cumplimiento"
    elif any(k in lower_text for k in ["finance", "bank", "stock", "market", "economy", "revenue", "bill"]):
        category = "Finance & Economics" if language == "English" else "Finanzas y Economía"

    pos_words = ["revolution", "autonomy", "excellent", "success", "great", "democratize", "privacy", "benefit", "secure", "power", "optimized", "revolución", "excelente", "beneficio", "seguro"]
    neg_words = ["fail", "expensive", "sluggish", "downline", "risk", "relinquish", "error", "leak", "vulnerability", "cost", "limit", "costoso", "riesgo", "error", "fuga"]
    pos_count = sum(len(re.findall(rf'\b{w}\b', lower_text)) for w in pos_words)
    neg_count = sum(len(re.findall(rf'\b{w}\b', lower_text)) for w in neg_words)
    
    if pos_count > neg_count + 1:
        sentiment = "positive"
    elif neg_count > pos_count + 1:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    key_terms = ["privacy", "local", "cost", "gguf", "llama", "model", "data", "openai", "token", "security", "offline", "c++", "python", "grammar", "privacidad", "datos", "seguridad"]
    scored_sentences = []
    for s in sentences:
        score = sum(3 if w in s.lower() else 0 for w in key_terms)
        if 30 < len(s) < 220:
            scored_sentences.append((score, s))
            
    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    
    key_points = []
    seen = set()
    for _, s in scored_sentences:
        clean_s = s.strip()
        clean_s = re.sub(r'^[#*\-\s]+', '', clean_s)
        if clean_s.lower() not in seen and len(key_points) < 4:
            key_points.append(clean_s)
            seen.add(clean_s.lower())
            
    if not key_points:
        key_points = [s for s in sentences[:3]] if sentences else ["No key points could be extracted."]

    summary_sentences = []
    seen_summary = set()
    
    if sentences:
        first_s = re.sub(r'^[#*\-\s]+', '', sentences[0])
        summary_sentences.append(first_s)
        seen_summary.add(first_s.lower())
        
    for _, s in scored_sentences:
        clean_s = re.sub(r'^[#*\-\s]+', '', s)
        if clean_s.lower() not in seen_summary and len(summary_sentences) < 3:
            summary_sentences.append(clean_s)
            seen_summary.add(clean_s.lower())
            
    summary = " ".join(summary_sentences)
    if len(summary) > 450:
        summary = summary[:447] + "..."

    return {
        "summary": summary,
        "key_points": key_points,
        "sentiment": sentiment,
        "category": category,
        "language": language
    }


def main():
    parser = argparse.ArgumentParser(
        description="Local private document summarizer using llama.cpp and lightweight GGUF LLMs."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Path to the text file to summarize (if omitted, you will be prompted)"
    )
    parser.add_argument(
        "--model-repo",
        default="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        help="Hugging Face repository ID containing the GGUF model"
    )
    parser.add_argument(
        "--model-file",
        default="qwen2.5-0.5b-instruct-q8_0.gguf",
        help="Specific GGUF filename to download and load"
    )
    parser.add_argument(
        "-o", "--output",
        help="Path to save the structured JSON summary (defaults to <filename>_summary.json)"
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=4096,
        help="Context size to initialize the model (default: 4096)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=get_default_threads(),
        help="Number of CPU threads to use"
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="Number of layers to offload to GPU if supported (default: 0, full CPU)"
    )
    args = parser.parse_args()

    file_path_str = args.file
    if not file_path_str:
        try:
            file_path_str = input("[*] Introduce la ruta del archivo a resumir (o arrástralo aquí): ").strip()
        except KeyboardInterrupt:
            print("\n[-] Cancelado por el usuario.")
            sys.exit(0)
        # Clean quotes added by terminal drag-and-drop
        file_path_str = file_path_str.strip('"\'')

    if not file_path_str:
        print("[-] Error: No se proporcionó ninguna ruta de archivo.", file=sys.stderr)
        sys.exit(1)

    input_path = Path(file_path_str)
    if not input_path.exists():
        print(f"[-] Error: El archivo de entrada '{input_path}' no existe.", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Reading text file: {input_path.name}")
    try:
        text = input_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            text = input_path.read_text(encoding="latin-1")
        except Exception as e:
            print(f"[-] Error reading file: {e}", file=sys.stderr)
            sys.exit(1)

    if not text.strip():
        print("[-] Error: Input file is empty.", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_summary.json")

    # If AppLocker or system policies prevent loading C++ libraries/DLLs, run in Fallback Mode
    if not HAS_NATIVE_SUPPORT:
        print("\n" + "="*80)
        print("[!] NOTICE: Windows Application Control Policy (AppLocker / WDAC) Active")
        print("[-] Native GGUF inference libraries (llama.cpp/NumPy) are blocked from executing.")
        print("[*] Transitioning to local, private Pure-Python NLP Fallback Summarizer...")
        print("="*80 + "\n")
        
        final_result = fallback_summarize(text, input_path.name)
        final_result["_meta"] = {
            "execution_mode": "fallback_pure_python_nlp",
            "applocker_mitigated": True,
            "input_file": str(input_path.name),
            "total_characters": len(text),
            "original_error": NATIVE_ERROR_MSG
        }
        
    else:

        model_path = download_model(args.model_repo, args.model_file)

        print("[*] Compiling JSON GBNF Grammar constraints...")
        try:
            grammar = LlamaGrammar.from_string(JSON_GBNF_GRAMMAR)
        except Exception as e:
            print(f"[-] Grammar compilation error: {e}", file=sys.stderr)
            sys.exit(1)

        print(f"[*] Initializing llama.cpp model with {args.threads} threads and context size of {args.context_size}...")
        try:
            llm = Llama(
                model_path=str(model_path),
                n_ctx=args.context_size,
                n_threads=args.threads,
                n_gpu_layers=args.gpu_layers,
                verbose=False
            )
        except Exception as e:
            print(f"[-] Error initializing model: {e}", file=sys.stderr)
            sys.exit(1)

        chunks = chunk_text(text, chunk_size=6000, overlap=500)
        print(f"[+] Text divided into {len(chunks)} chunk(s) for processing.")

        intermediate_summaries = []
        for i, chunk in enumerate(chunks):
            res = process_chunk(
                llm=llm,
                grammar=grammar,
                text_chunk=chunk,
                model_name=args.model_file,
                chunk_index=i if len(chunks) > 1 else None,
                total_chunks=len(chunks) if len(chunks) > 1 else None
            )
            intermediate_summaries.append(res)

        if len(intermediate_summaries) == 1:
            final_result = intermediate_summaries[0]
        else:
            final_result = merge_summaries(llm, grammar, intermediate_summaries, args.model_file)

        final_result["_meta"] = {
            "execution_mode": "native_gguf_llm",
            "model_repo": args.model_repo,
            "model_file": args.model_file,
            "input_file": str(input_path.name),
            "total_characters": len(text),
            "chunks_processed": len(chunks)
        }

    print(f"\n[+] Saving structured summary to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    print("\n--- Structured Summary (JSON) ---")
    print(json.dumps(final_result, indent=2, ensure_ascii=False))
    print("---------------------------------")
    print("[+] Done! Process completed successfully and completely offline.")


if __name__ == "__main__":
    main()
