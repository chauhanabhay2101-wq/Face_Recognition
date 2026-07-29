from flask import Flask, render_template, Response
import cv2
import face_recognition
import numpy as np
 
app = Flask(__name__)
 
# Use CAP_DSHOW on Windows for more reliable/faster camera access
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
 
# --- TEMPORARY DEBUG CHECK ---
_test_success, _test_frame = camera.read()
if _test_success:
    print(f"[DEBUG] Camera OK. Frame shape: {_test_frame.shape}, mean pixel value: {_test_frame.mean():.1f}")
else:
    print("[DEBUG] Camera FAILED to read a frame.")
# --- END DEBUG CHECK ---
 
# Load a sample picture and learn how to recognize it.
Mamitha_image = face_recognition.load_image_file("Mamitha/Mamitha.jpg")
Mamitha_face_encoding = face_recognition.face_encodings(Mamitha_image)[0]
 
# Load a second sample picture and learn how to recognize it.
ROHIT_image = face_recognition.load_image_file("ROHIT/ROHIT.jpg")
ROHIT_face_encoding = face_recognition.face_encodings(ROHIT_image)[0]

# Load a second sample picture and learn how to recognize it.
Abhay_image = face_recognition.load_image_file("Abhay/Abhay.jpg")
Abhay_face_encoding = face_recognition.face_encodings(Abhay_image)[0]

# Load a second sample picture and learn how to recognize it.
Ashish_image = face_recognition.load_image_file("Ashish/Ashish.jpg")
Ashish_face_encoding = face_recognition.face_encodings(Ashish_image)[0]

# Load a second sample picture and learn how to recognize it.
Ayush_image = face_recognition.load_image_file("Ayush/Ayush.jpg")
Ayush_face_encoding = face_recognition.face_encodings(Ayush_image)[0]

# Load a second sample picture and learn how to recognize it.
Om_image = face_recognition.load_image_file("Om/Om.jpg")
Om_face_encoding = face_recognition.face_encodings(Om_image)[0]
 
# Create arrays of known face encodings and their names
known_face_encodings = [
    Mamitha_face_encoding,
    ROHIT_face_encoding,
    Abhay_face_encoding,
    Ashish_face_encoding,
    Ayush_face_encoding,
    Om_face_encoding
]
known_face_names = [
    "Mamitha",
    "ROHIT",
    "Abhay",
    "Ashish",
    "Ayush",
    "Om"
]
 
# Initialize some variables (kept between frames so we can skip processing on most frames)
face_locations = []
face_names = []
frame_count = 0
PROCESS_EVERY_N_FRAMES = 5  # increase this number if it's still slow, decrease if you want faster updates
 
 
def gen_frames():
    global face_locations, face_names, frame_count
 
    while True:
        success, frame = camera.read()
        if not success:
            break
 
        frame_count += 1
 
        # Only run the expensive face recognition every Nth frame.
        # On the other frames we just reuse the last known locations/names,
        # so the video keeps streaming smoothly instead of freezing.
        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            # Resize frame of video to 1/4 size for faster face recognition processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            # Convert the image from BGR color (OpenCV) to RGB color (face_recognition)
            rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
 
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
 
            face_names = []
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Unknown"
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
                face_names.append(name)
 
        # Draw the (possibly reused) results on every frame so the video stays live
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
 
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
 
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
 
 
@app.route('/')
def index():
    return render_template('index.html')
 
 
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
 
 
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
 
