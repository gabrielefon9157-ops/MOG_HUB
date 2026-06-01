import cv2 as cv 
import mediapipe as mp
from mediapipe.tasks import python  
from mediapipe.tasks.python import vision
import urllib.request
import os 
import numpy as np 




MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("scaricando il modello ")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url,MODEL_PATH)



base_options = python.BaseOptions(model_asset_path = 'face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options = base_options,
                                      running_mode = vision.RunningMode.IMAGE,
                                      num_faces=1)
landmarker = vision.FaceLandmarker.create_from_options(options)



                
    
def calcola(frame, w, h, face_landmarks):
    # 1. Estrazione Coordinate Pixel
    # Centro e Asse
    nose = (int(face_landmarks[4].x * w), int(face_landmarks[4].y * h))
    chin = (int(face_landmarks[152].x * w), int(face_landmarks[152].y * h))
    forehead = (int(face_landmarks[10].x * w), int(face_landmarks[10].y * h))
    
    # Zigomi
    cheek_l = (int(face_landmarks[234].x * w), int(face_landmarks[234].y * h))
    cheek_r = (int(face_landmarks[454].x * w), int(face_landmarks[454].y * h))
    
    # Occhi
    eye_l_out = (int(face_landmarks[33].x * w), int(face_landmarks[33].y * h))
    eye_l_in = (int(face_landmarks[133].x * w), int(face_landmarks[133].y * h))
    eye_r_in = (int(face_landmarks[362].x * w), int(face_landmarks[362].y * h))
    eye_r_out = (int(face_landmarks[263].x * w), int(face_landmarks[263].y * h))
    
    # Naso & Bocca
    nose_l = (int(face_landmarks[102].x * w), int(face_landmarks[102].y * h))
    nose_r = (int(face_landmarks[329].x * w), int(face_landmarks[329].y * h))
    mouth_l = (int(face_landmarks[61].x * w), int(face_landmarks[61].y * h))
    mouth_r = (int(face_landmarks[291].x * w), int(face_landmarks[291].y * h))

    # ==========================================
    # 2. DISEGNO DEI COLLEGAMENTI (Linee del "Scanner")
    # ==========================================
    # Disegniamo solo 4 linee eleganti che mostrano lo scanner in azione:
    cv.line(frame, forehead, chin, (0, 255, 0), 1)       # Asse verticale centrale (verde)
    cv.line(frame, cheek_l, cheek_r, (255, 0, 0), 1)     # Larghezza viso (blu)
    cv.line(frame, eye_l_out, eye_r_out, (0, 255, 255), 1) # Linea degli occhi (gialla)
    cv.line(frame, mouth_l, mouth_r, (255, 255, 255), 1) # Larghezza bocca (bianca)

    # Disegniamo dei cerchietti piccoli solo sui punti estratti
    punti_chiave = [nose, chin, forehead, cheek_l, cheek_r, eye_l_out, eye_l_in, eye_r_in, eye_r_out, nose_l, nose_r, mouth_l, mouth_r]
    for p in punti_chiave:
        cv.circle(frame, p, 3, (0, 0, 255), -1) # Cerchietti rossi

    # ==========================================
    # 3. CALCOLI DELLE METRICHE
    # ==========================================
    # A. SIMMETRIA FACCiALE
    dist_sinistra = np.linalg.norm(np.array(nose) - np.array(cheek_l))
    dist_destra = np.linalg.norm(np.array(nose) - np.array(cheek_r))
    simmetria = (min(dist_sinistra, dist_destra) / max(dist_sinistra, dist_destra)) * 100
    
    # B. SPAZIATURA OCCHI (Larghezza occhio sinistro vs Spazio tra gli occhi)
    larg_occhio_sx = np.linalg.norm(np.array(eye_l_out) - np.array(eye_l_in))
    spazio_occhi = np.linalg.norm(np.array(eye_l_in) - np.array(eye_r_in))
    spaziatura_ratio = spazio_occhi / larg_occhio_sx # Dovrebbe essere vicino a 1.0
    
    # C. PROPORZIONE BOCCA-NASO (Larghezza Bocca vs Larghezza Naso)
    larg_naso = np.linalg.norm(np.array(nose_l) - np.array(nose_r))
    larg_bocca = np.linalg.norm(np.array(mouth_l) - np.array(mouth_r))
    bocca_naso_ratio = larg_bocca / larg_naso # Il rapporto aureo ideale è circa 1.618

    # Stampa i risultati nel terminale
    if cv.waitKey(1) & 0xff == ord('s'):
       print("\n--- ANALISI VOLTO ---")
       print(f"1. Simmetria Facciale: {simmetria:.1f}%")
       print(f"2. Rapporto Occhi (Ideale 1.0): {spaziatura_ratio:.2f}")
       print(f"3. Rapporto Bocca-Naso (Ideale 1.6): {bocca_naso_ratio:.2f}")
    



    
camera = cv.VideoCapture(0)
while camera.isOpened():
    ret ,frame = camera.read() 
    if not ret : break 
    frame = cv.flip(frame,1)
    frameRGB = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = frameRGB)

    results = landmarker.detect(mp_image)
    if results.face_landmarks:
        h , w , _  = frame.shape
        for face_landmarks in results.face_landmarks:
            for landmark in face_landmarks:
                x = int(w*landmark.x)
                y = int(h*landmark.y)
                distance = np.sqrt((x-w/2)**2 + (y-h/2)**2)
                cv.circle(frame,(x,y),1,(0,0,0),1)
                
    calcola(frame,w,h,face_landmarks)            

    cv.imshow("face Scanner", frame)
    if cv.waitKey(1)& 0xff == ord('q'):
        break
camera.release()
cv.destroyAllWindows()
    

