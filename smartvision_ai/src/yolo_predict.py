from ultralytics import YOLO

def predict(img,weights):
    m=YOLO(weights)
    r=m(img)
    return r