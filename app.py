
import os
import cv2
import numpy as np
import imageio
import flask
from flask import Flask, render_template, request, send_file, Response
from werkzeug.utils import secure_filename
from facify_lib.morpher import UniversalMorpher
import tempfile
import uuid

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Initialize Morpher
# Assuming the dat file is in the root or same dir as app.py for simplicity in Docker
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
morpher = UniversalMorpher(PREDICTOR_PATH)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/morph', methods=['POST'])
def morph():
    if 'src_image' not in request.files or 'dst_image' not in request.files:
        return "No file part", 400
        
    src_file = request.files['src_image']
    dst_file = request.files['dst_image']
    
    if src_file.filename == '' or dst_file.filename == '':
        return "No selected file", 400
        
    if src_file and allowed_file(src_file.filename) and dst_file and allowed_file(dst_file.filename):
        # Read files to numpy arrays
        src_bytes = np.frombuffer(src_file.read(), np.uint8)
        dst_bytes = np.frombuffer(dst_file.read(), np.uint8)
        
        src_img = cv2.imdecode(src_bytes, cv2.IMREAD_COLOR)
        dst_img = cv2.imdecode(dst_bytes, cv2.IMREAD_COLOR)
        
        if src_img is None or dst_img is None:
            return "Invalid image file", 400

        try:
            # Run morphing
            # Optimize parameters for web (shorter animation, fewer seeds)
            frames = morpher.create_morph(
                src_img, 
                dst_img, 
                num_frames=45, 
                fps=25, 
                resolution=500, # Lower resolution for speed
                num_seeds=5000  # Fewer seeds for speed
            )
            
            # Create GIF in memory
            # Add pause at the end
            final_frames = [frames[0]]*5 + frames + [frames[-1]]*20
            
            # Create a temporary file and ensure it is closed before sending
            fd, temp_filename = tempfile.mkstemp(suffix='.gif')
            os.close(fd)

            imageio.mimsave(temp_filename, final_frames, fps=25)
            
            # Schedule file deletion after request
            @flask.after_this_request
            def remove_file(response):
                try:
                    os.remove(temp_filename)
                except Exception as error:
                    app.logger.error("Error removing or closing downloaded file handle", error)
                return response

            return send_file(temp_filename, mimetype='image/gif', as_attachment=False)
            
        except Exception as e:
            return str(e), 500
            
    return "Invalid file type", 400

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
