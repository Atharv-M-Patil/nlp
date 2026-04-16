# -------------------- IMPORTS --------------------

import argparse  # For handling command-line arguments
import sys       # For reading input from terminal or piped input
from functools import lru_cache  # For caching model loading (optimization)

import torch  # PyTorch - used to run the deep learning model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # Hugging Face tools


# -------------------- MODEL CONFIG --------------------

MODEL_NAME = "t5-small"  # Pretrained summarization model


# -------------------- LOAD MODEL + TOKENIZER --------------------

@lru_cache(maxsize=1)  # Cache the result so model loads only once
def get_model_and_tokenizer():
    """
    Loads and returns the model and tokenizer.
    This function is cached to avoid reloading every time.
    """
    
    # Load tokenizer (converts text <-> tokens)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Load pretrained sequence-to-sequence model
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    
    # Set model to evaluation mode (no training behavior like dropout)
    model.eval()
    
    return model, tokenizer


# -------------------- SUMMARIZATION FUNCTION --------------------

def summarize_text(text: str, max_length: int = 120, min_length: int = 30) -> str:
    """
    Takes input text and returns a summarized version.
    """
    
    # Clean text by removing extra spaces/newlines
    cleaned_text = " ".join(text.split())

    # Check if text is empty
    if not cleaned_text:
        raise ValueError("No text provided for summarization.")

    # Count number of words in input
    word_count = len(cleaned_text.split())

    # Adjust max_length dynamically
    # Ensures it is at least 20 and not larger than input size
    max_length = max(20, min(max_length, max(20, word_count)))

    # Adjust min_length so it is valid and less than max_length
    min_length = max(10, min(min_length, max_length - 1))

    # Load model and tokenizer (cached)
    model, tokenizer = get_model_and_tokenizer()

    # Add task prefix required by T5
    prompt = f"summarize: {cleaned_text}"

    # Convert text into tokens (numbers)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",   # Return PyTorch tensors
        truncation=True,       # Cut input if too long
        max_length=1024,       # Max input size for model
    )

    # Disable gradient calculation (faster + less memory)
    with torch.no_grad():
        
        # Generate summary tokens
        generated_ids = model.generate(
            **inputs,                 # Input tokens
            max_new_tokens=max_length,  # Maximum output size
            min_new_tokens=min_length,  # Minimum output size
            do_sample=False,            # Deterministic output (no randomness)
            num_beams=4,                # Beam search (better results)
            length_penalty=2.0,         # Penalize long outputs
            early_stopping=True,        # Stop early if good result found
        )

    # Convert tokens back to readable text
    summary = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True  # Remove special tokens like <pad>
    ).strip()

    return summary


# -------------------- MAIN EXECUTION --------------------

if __name__ == "__main__":
    """
    This block runs only when the script is executed directly.
    """

    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Summarize plain text using a transformer model."
    )

    # Argument for input text (optional)
    parser.add_argument(
        "text",
        nargs="*",  # Accept multiple words
        help="Text to summarize. If omitted, reads from standard input.",
    )

    # Argument for max summary length
    parser.add_argument(
        "-m",
        "--max-length",
        type=int,
        default=120,
        help="Maximum summary length in tokens.",
    )

    # Argument for min summary length
    parser.add_argument(
        "-n",
        "--min-length",
        type=int,
        default=30,
        help="Minimum summary length in tokens.",
    )

    # Parse arguments from command line
    args = parser.parse_args()

    # -------------------- INPUT HANDLING --------------------

    # If text is passed as argument
    if args.text:
        text = " ".join(args.text).strip()

    else:
        # If running interactively (not piped input)
        if sys.stdin.isatty():
            print("Paste or type the text to summarize, then press Enter twice:")

            lines = []

            # Read multiple lines until empty line
            while True:
                line = input()
                if not line.strip():
                    break
                lines.append(line)

            text = " ".join(lines).strip()

        else:
            # If input is piped (e.g., cat file.txt | python script.py)
            text = sys.stdin.read().strip()

    # If still no input → exit
    if not text:
        raise SystemExit("No text provided for summarization.")

    # -------------------- RUN MODEL --------------------

    summary = summarize_text(
        text,
        max_length=args.max_length,
        min_length=args.min_length
    )

    # Print final summary
    print(summary)