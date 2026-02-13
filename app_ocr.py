'''
Initial environment:
conda create -n ollama python=3.11 tabulate pandas matplotlib
conda activate ollama
pip install ollama
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torchmetrics
pip install opencv-python

Ollama related:
install ollama app from https://ollama.com/download/windows
vision model: ollama pull deepseek-ocr:3b or ollama run deepseek-r1:1.5b
chat model: ollama pull deepseek-r1:1.5b
ollama list
cleanup: ollama rm deepseek-ocr:3b
ollama list

useful gpu commands: 
check gpu + vram usage: nvidia-smi
list gpu(s): nvidia-smi -L
list gpu memory usage: nvidia-smi -q -d MEMORY -l 2
daemon listing: nvidia-smi dmon --select=mu [-d 5]
'''

import os
import httpx
from ollama import Client
from torchmetrics.text import WordErrorRate, CharErrorRate
from my_timer import my_timer
import difflib
import webbrowser
from helpers import style_results_table
import re

# On Windows, setting this environment variable can speed up DeepSeek-OCR significantly.
os.environ['OLLAMA_FLASH_ATTENTION'] = '1'

# Detailed timeout configuration for model
timeout_config = httpx.Timeout(
    connect=5.0,    # Max 5 seconds to connect to the server
    read=180.0,     # Max 180 seconds to wait for the OCR transcription
    write=5.0,      # Max 5 seconds to send the image data
    pool=10.0       # Max 10 seconds for the connection pool
)

# Setup
OLLAMA_HOST = 'http://127.0.0.1:11434'
client = Client(host=OLLAMA_HOST, timeout=timeout_config)

wer_metric = WordErrorRate()
cer_metric = CharErrorRate()

MODEL_NAME_OCR = 'deepseek-ocr:3b'
MODEL_NAME_CHAT = 'deepseek-r1:1.5b'

def pull_model(model_name):
    """Ensures the required models are downloaded locally."""
    installed_models = [m.model for m in client.list().models]
    if model_name not in installed_models:
        print("🚀 Model not found. Downloading...")
        client.pull(model_name)

pull_model(MODEL_NAME_OCR)
pull_model(MODEL_NAME_CHAT)

file_pairs = [
    # use deskew_image.py if you have several rotated images to handle
    # keep prompts short to avoid timeouts

    # WER: 0.00% | CER: 0.00% | BOW: 100.00%
    {"image": "table1.png", "truth_file": "ground_truth/ground_truth_table1.html", "prompt": "<image>\nParse all charts and tables. Extract data as HTML tables."}, 

    # WER: 5.36% | CER: 2.84% | BOW: 95.12%
    {"image": "image_hw_clean.jpg", "truth_file": "ground_truth/ground_truth_hw_clean.txt", "prompt": "<image>What text is in this image of class notes? Do not guess, do not correct spelling, do not normalize the grammar, and maintain the original line breaks. Keep the case for each letter (upper/lower). If a word is illegible, represent it with [illegible].\n"}, 
    
    # # extract text from json ground_truth files: ((Get-Content -Raw eng_EU_025.json | ConvertFrom-Json).text) -join " " > eng_EU_025.txt
    # WER: 18.18% | CER: 8.60% | BOW: 85.19%
    {"image": "eng_EU_025.jpg", "truth_file": "ground_truth/ground_truth_eng_EU_025.txt", "prompt": "<image>\nWhat text is in this image of class notes? Do not guess, do not correct spelling, do not normalize the grammar, and maintain the original line breaks. Keep the case for each letter (upper/lower). If a word is illegible, represent it with [illegible].\n"}, 
    
    # WER: 13.71% | CER: 11.82% | BOW: 90.35%
    {"image": "invoice1.png", "truth_file": "ground_truth/ground_truth_invoice1.txt", "prompt": "<image>\nConvert this entire document to json"}, 

    # WER: 7.69% | CER: 9.62% | BOW: 100.00%
    {"image": "dl1.png", "truth_file": "ground_truth/ground_truth_dl1.txt", "prompt": "<image>\nConvert the document to markdown."}, 

    #  WER: 18.46% | CER: 15.11% | BOW: 87.93%
    {"image": "dl1.png", "truth_file": "ground_truth/ground_truth_dl1.txt", "prompt": "<image>\nWhat text is in this image of a drivers license? Do not guess, do not correct spelling, do not normalize the grammar, and maintain the original line breaks. Keep the case for each letter (upper/lower). If a word is illegible, represent it with [illegible].\n"},

    # WER: 24.62% | CER: 27.47% | BOW: 94.83%
    {"image": "dl1_rotated.png", "truth_file": "ground_truth/ground_truth_dl1.txt", "prompt": "<image>\nExtract Text from this image.\n"},

    # WER: 21.74% | CER: 19.45% | BOW: 79.10%
    # use the console diff for this example
    {"image": "deskewed_dl1_rotated.png", "truth_file": "ground_truth/ground_truth_dl1_rotated.txt", "prompt": "<image>\nWhat text is in this image of a drivers license?\n"},

    # WER: WER: 50.33% | CER: 39.97% | BOW: 63.91%
    {"image": "Document.jpg", "truth_file": "ground_truth/ground_truth_document.txt", "prompt": "<image>\nConvert this entire document to markdown"}, 

    # these prompts confused the model enough that it would hit the timeout of 180s before arriving at an answer
    # WER: 0.00% | CER: 0.00% | BOW: 100.00%
    # {"image": "deskewed_dl1_rotated.png", "truth_file": "ground_truth_filtered_dl1_rotated.txt", "prompt": "<image>\nAct as a document scanner. Locate and transcribe the following fields from this ID: ID Number, Full Name, Address, Date of Birth, and Expiration Date. Output only the field names and their values. Do not describe the card's appearance.\n"},  
        
    # WER: 90.77% | CER: 68.17% | BOW: 14.63%
    # {"image": "deskewed_dl1_rotated.png", "truth_file": "ground_truth_filtered_dl1_rotated.txt", "prompt": "<image>\nAct as a document scanner. Locate and transcribe the following fields from this ID: ID Number, Full Name, Address, Date of Birth, and Expiration Date. Output in json format\n"},  

]

def warm_up_model(model_name):
    print(f"🔥 Warming up {model_name}...")
    # A tiny request just to force the model into VRAM
    client.generate(model=model_name, prompt="hi", keep_alive=-1)
    print("✅ Model is up and running.")

# in case the model is large and the load time is slow, try this. In our case, we didn't need it.
# warm_up_model(MODEL_NAME_OCR)

# BOW: Information Extraction Accuracy (ignores order) vs WER: Sequential Accuracy
def calculate_bag_of_words_accuracy(prediction, ground_truth):
    """Measures Information Extraction accuracy (ignores word order)."""
    # Convert to sets (removes duplicates and ignores order)
    pred_set = set(prediction.lower().split())
    gt_set = set(ground_truth.lower().split())
    # Calculate how many truth words were found
    intersection = pred_set.intersection(gt_set)
    if not gt_set: return 0.0
    return (len(intersection) / len(gt_set))

# load text from ground truth file for comparision to model prediction
def get_text_from_file(file_path):
    """Reads the ground truth text from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read().strip()

def generate_diff_report(image_name, ground_truth, prediction):
    """Generates an HTML side-by-side comparison and a console diff."""
    # Prepare the lines for comparison
    gt_lines = ground_truth.splitlines()
    pred_lines = prediction.splitlines()
    # Create a side-by-side HTML report (The "Lead Dev" way)
    html_diff = difflib.HtmlDiff().make_file(
        gt_lines, 
        pred_lines, 
        fromdesc='Ground Truth', 
        todesc=f'Model Prediction ({image_name})'
    )
    os.makedirs("html_diff_files", exist_ok=True)
    html_filename = f"html_diff_files/diff_{os.path.splitext(image_name)[0]}.html"
    with open(html_filename, 'w', encoding='utf-8') as f:
        f.write(html_diff)
    # Create a simple console-friendly diff (The "Quick Check" way)
    # '+' means the model added something, '-' means it missed something

    # generate a git diff style output - easy to read
    console_diff = difflib.unified_diff(
        ground_truth.splitlines(), 
        prediction.splitlines(), 
        fromfile='Truth', 
        tofile='Model'
    )

    print(f"📊 Diff Report generated: {html_filename}")
    webbrowser.open(f"file://{os.path.abspath(html_filename)}")
    return "".join(console_diff)

def normalize_for_metrics(text):
    """Cleans text for fair WER/CER comparison."""
    return " ".join(text.lower().split())

@my_timer
def run_deepseek_ocr(image_path, prompt):
    """Sends local image to DeepSeek-OCR for transcription."""
    with open(image_path, 'rb') as f:
        img_bytes = f.read()
    try:
        response = client.generate(
            model=MODEL_NAME_OCR,
            prompt=prompt,
            images=[img_bytes],
            # format='json',
            options={'temperature': 0,
                     'keep_alive': 0,  # Release VRAM immediately for the next model
                     # keep_alive:-1, # keep model loaded into GPU memory, restart ollama service when finished
                     'num_ctx': 8192 # Ensure the context window is large enough for the image tokens
                    }
        )
        prediction = response['response'].strip()
        return re.sub(r'  \n', '\n', prediction) # Clean up extra spacing
    except httpx.ReadTimeout:
        print("⏳ Error: The OCR task took too long and timed out!")
        return ""
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")

@my_timer
def run_deepseek_chat(prompt="Correct any obvious mistakes in this transcription"):
    """Passes OCR output to a reasoning model for post-processing."""
    try:
        response = client.generate(
            model=MODEL_NAME_CHAT,
            prompt=prompt,
            options={'temperature': 0,
                     'num_ctx': 8192  # Ensure the context window is large enough for the chat
                    }
        )
        return response['response'].strip()
    except httpx.ReadTimeout:
        print("⏳ Error: The chat task took too long and timed out!")
        return ""
    except Exception as e:
        return ""

# main section
if __name__ == "__main__":
    print(f"🕵️  Starting Audit using {MODEL_NAME_OCR}...")
    print("=" * 60)

    all_results = []
    os.makedirs("results", exist_ok=True)

    for pair in file_pairs:
        img_path = pair['image']
        txt_path = pair['truth_file']
        prompt = pair['prompt']

        if not os.path.exists(f"images/{img_path}") or not os.path.exists(txt_path):
        # if not os.path.exists(img_path) or not os.path.exists(txt_path):
            print(f"⚠️ Missing file: images/{img_path} or {txt_path}")
            continue

        # Load Ground Truth and Get Prediction
        ground_truth = get_text_from_file(txt_path)
        prediction = run_deepseek_ocr(f"images/{img_path}", prompt)

        # Create the new filename (e.g., table1.png -> prediction_table1.txt)
        base_name = os.path.basename(img_path)             # Get just 'table1.png'
        name_only = os.path.splitext(base_name)[0]         # Get just 'table1'
        pred_file_name = os.path.join("results", f"prediction_{name_only}.txt") # Create 'prediction_table1.txt'

        # Save to file
        with open(pred_file_name, 'w', encoding='utf-8') as f:
            f.write(prediction)

        print(f"💾 Prediction saved to: {pred_file_name}")

        # NEW: Generate the Diff Report
        console_diff = generate_diff_report(img_path, ground_truth, prediction)
        # print(f"Diff Report: {console_diff}")

        # 2nd level process to try and correct any OCR mistakes (optional) 
        # Image -> OCR -> Reasoning
        response = run_deepseek_chat(f"Correct any obvious mistakes in this transcription ' {prediction} '")
        print(f"🤖 2nd level: {response}")

        # Calculate Accuracy 
        # wer = wer_metric(prediction, ground_truth).item()
        wer = wer_metric(
            normalize_for_metrics(prediction),
            normalize_for_metrics(ground_truth)
        ).item()

        cer = cer_metric(prediction, ground_truth).item()
        bow_acc = calculate_bag_of_words_accuracy(prediction, ground_truth)

        status = "✅ PASS" if wer < 0.15 else "⚠️ REVIEW"
        all_results.append({"image": img_path , "wer": wer, "cer": cer, "bow": bow_acc, "status": status})

        print(f"🖼️ Image: {img_path}")
        print(f"🕵️ Prompt: {prompt}")
        print(f"📖 Truth:  {ground_truth[:50]}...") # Show first 50 chars
        print(f"🤖 Model:  {prediction[:50]}...")
        print(f"📊 Stats:  WER: {wer:.2%} | CER: {cer:.2%} | BOW: {bow_acc:.2%}")
        print("-" * 60)

    # Final Aggregated Stats
    if all_results:
        avg_wer = sum(r['wer'] for r in all_results) / len(all_results)
        avg_cer = sum(r['cer'] for r in all_results) / len(all_results)
        print(f"\n🏆 FINAL BENCHMARK RESULTS")
        print(f"Average WER: {avg_wer:.2%}")
        print(f"Average CER: {avg_cer:.2%}")

    style_results_table(all_results)
