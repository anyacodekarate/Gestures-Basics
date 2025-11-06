import cv2
import numpy as np

cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: COULD NOT OPEN WEBCAM")
    exit()
while True:
    ret,frame=cap.read()
    if not ret:
        print("ERROR : FAILED TO CAPTURE IMAGE")
        break
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    lowers=np.array([0,20,70],dtype=np.uint8)
    uppers=np.array([20,255,255],dtype=np.uint8)
    mask=cv2.inRange(hsv,lowers,uppers)
    result=cv2.bitwise_and(frame,frame,mask=mask)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        maxc=max(contours,key=cv2.contourArea)
        if cv2.contourArea(maxc)>500:
            x,y,w,h=cv2.boundingRect(maxc)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            centerx=int(x+w/2)
            centery=int(y+h/2)
            cv2.circle(frame,(centerx,centery),5,(0,0,255),-1)
        cv2.imshow("ORIGINAL FRAME",frame)
        cv2.imshow("FILTERED IMAGE",result)
        if cv2.waitKey(1)& 0xFF==ord('q'):
            break
cap.release()
cv2.destroyAllWindows()
