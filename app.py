import os, sqlite3, uuid, json, time
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import cv2
import numpy as np

APP_DIR=os.path.dirname(os.path.abspath(__file__))
DB=os.path.join(APP_DIR,"palmone.db")
DATA=os.path.join(APP_DIR,"dataset")
os.makedirs(DATA,exist_ok=True)
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=12*1024*1024
ALLOWED={"jpg","jpeg","png","webp"}

def db():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row
    return c

def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users(
            id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS transactions(
            id TEXT PRIMARY KEY, recipient TEXT, amount REAL, sender_id TEXT,
            status TEXT, created_at TEXT)""")

def hand_crop(img):
    """Return a palm-region crop using MediaPipe landmarks when available."""
    try:
        import mediapipe as mp
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        hands=mp.solutions.hands.Hands(static_image_mode=True,max_num_hands=1,
              min_detection_confidence=0.45)
        result=hands.process(rgb); hands.close()
        if result.multi_hand_landmarks:
            h,w=img.shape[:2]; lm=result.multi_hand_landmarks[0].landmark
            # Palm ROI bounded by wrist and the four MCP joints.
            ids=[0,5,9,13,17]
            pts=np.array([[int(lm[i].x*w),int(lm[i].y*h)] for i in ids])
            x,y,bw,bh=cv2.boundingRect(pts)
            pad=int(max(bw,bh)*0.18)
            x0=max(0,x-pad); y0=max(0,y-pad); x1=min(w,x+bw+pad); y1=min(h,y+bh+pad)
            crop=img[y0:y1,x0:x1]
            if crop.size: return crop, True
    except Exception:
        pass
    # Fallback for dataset capture: central crop, with a clear warning in UI.
    h,w=img.shape[:2]
    s=int(min(h,w)*0.72); x=(w-s)//2; y=(h-s)//2
    return img[y:y+s,x:x+s], False

def descriptor(img):
    crop, detected=hand_crop(img)
    if crop is None or crop.size==0: return None, detected
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    gray=cv2.resize(gray,(320,320))
    gray=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray)
    orb=cv2.ORB_create(nfeatures=700,scaleFactor=1.2,nlevels=8)
    kp,des=orb.detectAndCompute(gray,None)
    return des, detected

def save_sample(user_id, raw, filename):
    arr=np.frombuffer(raw,np.uint8); img=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if img is None: return False, "Could not read image"
    folder=os.path.join(DATA,user_id); os.makedirs(folder,exist_ok=True)
    safe=secure_filename(filename) or "palm.jpg"
    path=os.path.join(folder,f"{uuid.uuid4().hex[:8]}_{safe}")
    cv2.imwrite(path,img)
    return True,path

def get_user_descriptors(user_id):
    folder=os.path.join(DATA,user_id); out=[]
    if not os.path.isdir(folder): return out
    for name in os.listdir(folder):
        if name.lower().endswith((".jpg",".jpeg",".png",".webp")):
            img=cv2.imread(os.path.join(folder,name))
            if img is not None:
                des,_=descriptor(img)
                if des is not None and len(des)>=8: out.append(des)
    return out

def match_live(raw):
    arr=np.frombuffer(raw,np.uint8); img=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if img is None: return {"ok":False,"message":"Camera frame could not be read"}
    live,detected=descriptor(img)
    if live is None or len(live)<8:
        return {"ok":False,"message":"Palm features not clear. Adjust your hand and lighting."}
    with db() as c: users=c.execute("SELECT id,name FROM users").fetchall()
    bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    best=None; best_score=0
    for user in users:
        scores=[]
        for sample in get_user_descriptors(user["id"]):
            try:
                matches=bf.match(live,sample)
                good=[m for m in matches if m.distance<55]
                scores.append(len(good))
            except Exception: pass
        score=max(scores) if scores else 0
        if score>best_score: best_score=score; best=user
    # Conservative demo threshold; this is not a production-grade biometric matcher.
    if best and best_score>=18:
        return {"ok":True,"verified":True,"name":best["name"],"user_id":best["id"],
                "score":best_score,"landmarks_available":detected}
    return {"ok":True,"verified":False,"message":"Identity not verified. Try again with a clear palm.",
            "score":best_score,"landmarks_available":detected}

@app.route("/")
def home(): return render_template("index.html")

@app.route("/api/users",methods=["GET"])
def users():
    with db() as c:
        rows=c.execute("SELECT id,name,created_at FROM users ORDER BY created_at DESC").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/register",methods=["POST"])
def register():
    name=request.form.get("name","").strip()
    uploads=request.files.getlist("images")
    if not name: return jsonify(ok=False,message="Enter a person's name"),400
    if not uploads or not any(f.filename for f in uploads):
        return jsonify(ok=False,message="Upload at least 3 palm images"),400
    uid="user_"+uuid.uuid4().hex[:8]
    with db() as c: c.execute("INSERT INTO users VALUES(?,?,?)",(uid,name,datetime.now().isoformat(timespec="seconds")))
    saved=0
    for f in uploads:
        if not f.filename: continue
        ext=f.filename.rsplit(".",1)[-1].lower()
        if ext not in ALLOWED: continue
        ok,_=save_sample(uid,f.read(),f.filename)
        saved+=int(ok)
    if saved<3:
        with db() as c: c.execute("DELETE FROM users WHERE id=?",(uid,))
        import shutil; shutil.rmtree(os.path.join(DATA,uid),ignore_errors=True)
        return jsonify(ok=False,message="Please provide at least 3 valid JPG/PNG images"),400
    return jsonify(ok=True,message=f"Registered {name} with {saved} images. Add 10–20 varied images for better testing.",user_id=uid)

@app.route("/api/scan",methods=["POST"])
def scan():
    if "frame" not in request.files: return jsonify(ok=False,message="No camera frame received"),400
    return jsonify(match_live(request.files["frame"].read()))

@app.route("/api/pay",methods=["POST"])
def pay():
    data=request.get_json(force=True)
    recipient=(data.get("recipient") or "").strip()
    try: amount=float(data.get("amount"))
    except Exception: return jsonify(ok=False,message="Enter a valid amount"),400
    user_id=data.get("user_id")
    if not recipient or amount<=0 or amount>100000:
        return jsonify(ok=False,message="Check recipient and amount"),400
    with db() as c:
        user=c.execute("SELECT id,name FROM users WHERE id=?",(user_id,)).fetchone()
        if not user: return jsonify(ok=False,message="Verified user not found"),400
        txid="P1"+uuid.uuid4().hex[:10].upper()
        c.execute("INSERT INTO transactions VALUES(?,?,?,?,?,?)",
            (txid,recipient,amount,user_id,"DEMO_SUCCESS",datetime.now().isoformat(timespec="seconds")))
    return jsonify(ok=True,transaction_id=txid,amount=amount,recipient=recipient,
                   sender=user["name"],message="Demo payment recorded successfully")

@app.route("/api/transactions")
def transactions():
    with db() as c:
        rows=c.execute("""SELECT t.*,u.name FROM transactions t LEFT JOIN users u
                          ON t.sender_id=u.id ORDER BY t.created_at DESC LIMIT 30""").fetchall()
    return jsonify([dict(r) for r in rows])

init_db()
if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000,debug=True)
