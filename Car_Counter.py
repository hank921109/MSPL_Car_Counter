from ultralytics import YOLO
import math
import cv2 
import cvzone
from sort import *

# 載入影片,載入模型
cap = cv2.VideoCapture("/Users/bingli/Desktop/台科大/實驗室訓練/Car_Counter/Data/cars.mp4")
model = YOLO("../Yolo-Weights/yolov8m.pt")

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

# 載入遮罩圖片，把不要計算的地方排除
mask = cv2.imread("/Users/bingli/Desktop/台科大/實驗室訓練/Car_Counter/Data/mask.png")

# Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3) # max_age 是物體消失後還能被追蹤的幀數, min_hits 是物體被追蹤到的最少幀數, iou_threshold 是用來判斷兩個邊界框是否屬於同一個物體的閾值

limits = [400,293,673,297] # 計數線的座標，格式為 [x1, y1, x2, y2]
totalCount = [] # 用來存放已經計數過的物體的 ID，避免重複計數

while True:
    success, img = cap.read()
    
    # 確保 mask 的大小與 img 一致
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
    imageRegion = cv2.bitwise_and(img, mask) # 把影片與遮罩圖片做 bitwise_and 運算，得到只包含要計算的區域的圖片

    imgGraphics = cv2.imread("/Users/bingli/Desktop/台科大/實驗室訓練/Car_Counter/Data/graphics.png",cv2.IMREAD_UNCHANGED)
    img = cvzone.overlayPNG(img, imgGraphics, (0, 0)) # 把圖形疊加在影片上

    results = model(imageRegion, stream=True)
    detentions = np.empty((0, 5)) # detentions 是一個空的 numpy array，用來存放每一幀的偵測結果，格式為 [x1, y1, x2, y2, conf]

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding Box 邊界框
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3) 
            w, h = x2 - x1, y2 - y1
                              
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]
            
            # if currentClass in "car a" and conf > 0.3: # 如果偵測到的物體是車子 & confidence > 0.3
            target_classes = ["car", "truck", "bus", "motorbike"]
            if currentClass in target_classes and conf > 0.5:
                # cvzone.putTextRect(img, f'{currentClass} {conf}', (max(0, x1), max(35, y1)), 
                #                    scale=1, thickness=1, offset=3) # scale 是字體大小, thickness 是字體粗細, offset 是文字與邊界框的距離
                # cvzone.cornerRect(img, (x1, y1, w, h),l=9,rt= 5)   # l 是邊界框的長度, rt 是邊界框的圓角半徑
                currentArray = np.array([x1, y1, x2, y2, conf])    # currentArray 是一個 numpy array，用來存放當前偵測到的物體的邊界框和 confidence，格式為 [x1, y1, x2, y2, conf]
                detentions = np.vstack((detentions, currentArray)) 

    resultsTracker = tracker.update(detentions) # 更新追蹤器
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5) # 畫出計數線

    for result in resultsTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        print(result)
        cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), l=9, rt=2, colorR=(255, 0, 255))
        cvzone.putTextRect(img, f' {int(id)}', (max(0, x1), max(35, y1)), 
                                   scale=2, thickness=3, offset=10)
        
        curr_w, curr_h = x2 - x1, y2 - y1
        cx, cy = x1 + curr_w // 2, y1 + curr_h // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED) # 在中心點畫一個圓

        if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[1] + 15: # 如果中心點在計數線的範圍內
            if totalCount.count(id) == 0: # 如果這個物體的 ID 沒有在 totalCount 中出現過，表示這個物體還沒有被計數過
                totalCount.append(id) # 把物體的 ID 加入 totalCount
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5) # 畫出計數線

    # cvzone.putTextRect(img, f' Count: {len(totalCount)}', (50, 50))
    cv2.putText(img, str(len(totalCount)), (255, 100), cv2.FONT_HERSHEY_PLAIN, 5, (50, 50, 255), 8)

    cv2.imshow("Image", img)
    # cv2.imshow("ImageRegion", imageRegion)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('p'):
        cv2.waitKey(0)