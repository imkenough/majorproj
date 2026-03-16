import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dashboard.predictor import DashboardPredictor

# Initialize predictor
predictor = DashboardPredictor()

def detect_attacks(file):
    if file is None:
        return "Please upload a CSV file.", None, None
    
    # 1. Read file
    try:
        df = pd.read_csv(file.name)
    except Exception as e:
        return f"Error reading file: {e}", None, None
    
    # 2. Preprocess
    X_scaled, numeric_cols = predictor.preprocess_input(df)
    
    # 3. Predict
    predictions, errors = predictor.predict(X_scaled)
    
    # 4. Results
    df['Anomaly_Score'] = errors
    df['Prediction'] = ["Attack (Zero-Day)" if p == 1 else "Normal (Benign)" for p in predictions]
    
    summary = f"Analysis Complete.\nDetected {sum(predictions)} Anomalies out of {len(predictions)} samples."
    
    # 5. Visualization - Reconstruction Error Plot
    plt.figure(figsize=(10, 5))
    plt.axhline(y=predictor.threshold, color='r', linestyle='--', label='Threshold')
    plt.plot(errors, marker='o', linestyle='', alpha=0.5, label='Samples')
    plt.yscale('log')
    plt.xlabel("Sample Index")
    plt.ylabel("Reconstruction Error (MSE) - Log Scale")
    plt.title("Zero-Day Anomaly Detection Score Distribution")
    plt.legend()
    plot_path = "results/dashboard_last_run.png"
    plt.savefig(plot_path)
    plt.close()
    
    # Just return top 50 rows for display
    display_df = df[['Anomaly_Score', 'Prediction'] + numeric_cols[:5]].head(50)
    
    return summary, display_df, plot_path

# UI Design
with gr.Blocks(title="Zero-Day Attack Detector") as demo:
    gr.Markdown("# Zero-Day Attack Detection System")
    gr.Markdown("### Transformer Autoencoder with Reconstruction Error Analysis")
    
    with gr.Row():
        file_input = gr.File(label="Upload Network Traffic CSV", file_types=[".csv"])
        analyze_btn = gr.Button("Detect Anomalies", variant="primary")
        
    with gr.Row():
        summary_output = gr.Textbox(label="Detection Summary")
        
    with gr.Row():
        with gr.Column(scale=2):
            table_output = gr.DataFrame(label="Prediction Results (Top 50)")
        with gr.Column(scale=1):
            plot_output = gr.Image(label="Anomaly Score Visualization")
            
    analyze_btn.click(
        fn=detect_attacks,
        inputs=file_input,
        outputs=[summary_output, table_output, plot_output]
    )
    
    gr.Markdown("---")
    gr.Markdown("### Developed for Major Project - Zero-Day Generalization via Transformers")

if __name__ == "__main__":
    demo.launch(share=False)
