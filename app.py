import os
import torch
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues
import matplotlib.pyplot as plt

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['OUTPUT_FOLDER'] = 'static/output/'
PLOT_FOLDER = 'static/plots/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

# Load YOLO model
MODEL_PATH = "trained_model.pt"
model = YOLO(MODEL_PATH)

def calculate_rescue_probability(count, low_threshold=5, high_threshold=10):
    if count >= high_threshold:
        return "High"
    elif count >= low_threshold:
        return "Medium"
    else:
        return "Low"

def generate_plots(boxes, confs, count, image_basename, img_size):
    plot_urls = []

    # Plot 1: Chance of Survival vs. Number of Humans Detected (Line Plot)
    x_vals = np.arange(0, 21)
    y_vals = [max(0, 100 - 5 * x) for x in x_vals]
    plt.figure()
    plt.plot(x_vals, y_vals, marker='o', color='purple', label='Survival Chance Curve')
    actual_chance = max(0, 100 - 5 * count)
    plt.scatter([count], [actual_chance], color='red', s=100, zorder=5, label='Current Detection')
    plt.xlabel('Number of Humans Detected')
    plt.ylabel('Chance of Survival (%)')
    plt.title('Chance of Survival vs Number of Humans Detected')
    plt.legend()
    plot1_name = image_basename.replace('.', '_') + '_plot1.png'
    plot1_path = os.path.join(PLOT_FOLDER, plot1_name)
    plt.savefig(plot1_path)
    plt.close()
    plot_urls.append(url_for('static', filename=f'plots/{plot1_name}'))

    # Plot 2: Positions of Humans Detected in the Image
    if boxes.size != 0:
        centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
        centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
    else:
        centers_x = []
        centers_y = []
    plt.figure()
    plt.scatter(centers_x, centers_y, color='orange')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Positions of Humans in Image')
    plt.xlim(0, img_size[0])
    plt.ylim(img_size[1], 0)  # invert y-axis to match image coordinates
    plot2_name = image_basename.replace('.', '_') + '_plot2.png'
    plot2_path = os.path.join(PLOT_FOLDER, plot2_name)
    plt.savefig(plot2_path)
    plt.close()
    plot_urls.append(url_for('static', filename=f'plots/{plot2_name}'))

    # Plot 3: Confidence Scores of Detected Humans in Bar Plot
    plt.figure()
    indices = list(range(1, len(confs) + 1))
    plt.bar(indices, confs, color='teal')
    plt.xlabel('Detection Index')
    plt.ylabel('Confidence Score')
    plt.title('Confidence Scores of Detected Humans')
    plot3_name = image_basename.replace('.', '_') + '_plot3.png'
    plot3_path = os.path.join(PLOT_FOLDER, plot3_name)
    plt.savefig(plot3_path)
    plt.close()
    plot_urls.append(url_for('static', filename=f'plots/{plot3_name}'))

    return plot_urls

def process_image(image_path):
    img = Image.open(image_path)
    width, height = img.size
    
    # Run inference
    results = model.predict(img, verbose=False)
    
    # Save image with bounding boxes
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], os.path.basename(image_path))
    results[0].save(output_path)
    
    num_detections = len(results[0].boxes)
    rescue_probability = calculate_rescue_probability(num_detections)
    
    try:
        boxes = results[0].boxes.xyxy.cpu().numpy() if num_detections > 0 else np.array([])
        confs = results[0].boxes.conf.cpu().numpy() if num_detections > 0 else np.array([])
    except Exception as e:
        boxes = np.array([])
        confs = np.array([])
    
    plots = generate_plots(boxes, confs, num_detections, os.path.basename(image_path), (width, height))
    return output_path, num_detections, rescue_probability, plots

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    # Check if any files were provided
    if 'file' not in request.files:
        return redirect(request.url)
    
    files = request.files.getlist('file')
    if not files or files[0].filename == '':
        return redirect(request.url)
    
    results_list = []
    
    for file in files:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        output_path, count, rescue_probability, plots = process_image(filepath)
        results_list.append({
            'output_image': url_for('static', filename=f'output/{os.path.basename(output_path)}'),
            'count': count,
            'rescue_probability': rescue_probability,
            'plots': plots,
            'filename': filename
        })
    
    return jsonify({'results': results_list})

if __name__ == '__main__':
    app.run(debug=True)
