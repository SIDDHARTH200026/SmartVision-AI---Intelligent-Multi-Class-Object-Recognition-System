from ultralytics import YOLO

def train(data):
    m=YOLO("yolov8n.pt")
    m.train(data=data,epochs=50,imgsz=640)

if __name__=="__main__":
    train("configs/data.yaml")