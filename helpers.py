import webbrowser
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def apply_heatmap(df):
    return df.style.background_gradient(
        cmap='RdYlGn_r',  # Red-Yellow-Green (Reversed: Red is high, Green is low)
        subset=['wer', 'cer'],
        vmin=0, vmax=0.3  # Focuses the color intensity on the 0-30% range
    ).background_gradient(
        cmap='RdYlGn',    # Standard Red-Yellow-Green (Green is high, Red is low)
        subset=['bow'],
        vmin=0.7, vmax=1.0 # Focuses color on the 70-100% range
    ).format({
        'wer': '{:.2%}',
        'cer': '{:.2%}',
        'bow': '{:.2%}'
    })

def style_results_table(all_results):
    # 1. Create the DataFrame
    df = pd.DataFrame(all_results)
    print(f"results table:\n{df}")
    df.to_csv('results/ocr_audit_results.csv', index=False)
    print("\n💾 Results saved to ocr_audit_results.csv")

    styled_df = apply_heatmap(df)
    html_filename = "results/audit_results.html"

    with open(html_filename, "w", encoding="utf-8") as f:
        f.write(styled_df.to_html())
    
    webbrowser.open(f"file://{os.path.abspath(html_filename)}")

    # 2. Create the Bar Chart
    labels = df['image']
    wer_vals = df['wer']
    cer_vals = df['cer']

    x = np.arange(len(labels))  # label locations
    width = 0.35               # width of the bars

    fig, ax = plt.subplots(figsize=(12, 7))
    rects1 = ax.bar(x - width/3, wer_vals, width, label='WER (Word Error Rate)', color='#3498db')
    rects2 = ax.bar(x + width/3, cer_vals, width, label='CER (Char Error Rate)', color='#e74c3c')

    # Styling
    ax.set_ylabel('Error Rate (Lower is Better)')
    ax.set_title('OCR Accuracy Benchmark: DeepSeek-OCR vs Ground Truth')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Add percentage labels on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1%}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig('ocr_benchmark_chart.png', dpi=300) # Save as high-res for video
    print("📊 Bar chart generated: ocr_benchmark_chart.png")

