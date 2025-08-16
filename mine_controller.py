from controller import Robot
import math
import os
import cv2
import threading
from ultralytics import YOLO
import random

class armController():

    def __init__(self):
    
        self.DPR = 0.01744444444
        self.RTD_MF = 180 / math.pi;
        self.WPP = 0.311 / 1080;
        
        # Define motor names
        self.motor_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint",
                            "wrist_2_joint","wrist_3_joint"]
                            
        self.fingures_names = ["finger_1","finger_2","finger_middle"]
        
        # Create a robot instance
        self.robot = Robot()
        
        # Get time step
        self.timeStep = int(self.robot.getBasicTimeStep())
        
        # Get motor devices
        self.motors = [self.robot.getDevice(name) for name in self.motor_names]
        
        for i in range(len(self.motors)):
            posSensor = self.motors[i].getPositionSensor();
            posSensor.enable(self.timeStep)
        
        
        self.fingers = [[self.robot.getDevice(str(subname + "_joint_" + str(i))) for i in range(1, 4)] for subname in self.fingures_names]
        
        for i in range(len(self.fingers)):
            for j in range(len(self.fingers[i])):
                posSensor = self.fingers[i][j].getPositionSensor()
                posSensor.enable(self.timeStep)
        
        
        #enable camera
        self.cam = self.robot.getDevice("camera")
        self.cam.enable(self.timeStep);
        
        #Distance sensor
        self.disSensor = self.robot.getDevice("distance sensor")
        self.disSensor.enable(self.timeStep);
        
        self.distance_sensor_obj = self.robot.getDevice("distance sensor_obj")
        self.distance_sensor_obj.enable(self.timeStep);
        
        self.image_directory = "C:\\Users\\HP\\Desktop\\Image"
        self.Predefined_task = ['PUSH','PULL', 'PICK', 'HOLD', 'PRESS', 'DROP', 'RELEASE']
        self.classes_yolo8 = [
                "Person", "Bicycle", "Car", "Motorcycle", "Airplane", "Bus", "Train", "Truck", 
                "Boat", "Traffic light", "Fire hydrant", "Stop sign", "Parking meter", "Bench", 
                "Bird", "Cat", "Dog", "Horse", "Sheep", "Cow", "Elephant", "Bear", "Zebra", 
                "Giraffe", "Backpack", "Umbrella", "Handbag", "Tie", "Suitcase", "Frisbee", 
                "Skis", "Snowboard", "Sports ball", "Kite", "Baseball bat", "Baseball glove", 
                "Skateboard", "Surfboard", "Tennis racket", "Bottle", "Wine glass", "Cup", 
                "Fork", "Knife", "Spoon", "Bowl", "Banana", "Apple", "Sandwich", "Orange", 
                "Broccoli", "Carrot", "Hot dog", "Pizza", "Donut", "Cake", "Chair", "Couch", 
                "Potted plant", "Bed", "Dining table", "Toilet", "TV", "Laptop", "Mouse", 
                "Remote", "Keyboard", "Cell phone", "Microwave", "Oven", "Toaster", "Sink", 
                "Refrigerator", "Book", "Clock", "Vase", "Scissors", "Teddy bear", "Hair drier", "Toothbrush"
            ]
        
        self.myModel = YOLO('yolov8n.pt',verbose=False)
        self.detected_labels = list()
        self.dit_thread = self.detection_thread = self.input_thread = self.display_thread = self.communication_thread=None
        self.stop_detection = False
        self.object_selected = False
        self.object_to_localize = dict()
        self.shw_label = None
        self.height = Width = None
        self.man_command=None
        self.motor_degree=None
        self.find_object = True
        self.aligned = None
        self.queue = []
        
    def step(self):
        """
        Perform one simulation step.
        """
        if self.robot.step(self.time_step) == -1:
            sys.exit(0)

    def wait(self, sec):
        """
        Wait passively for the specified duration.
        """
        start_time = self.robot.getTime()
        while start_time + sec > self.robot.getTime():
            self.robot.step(64)
            
                   
    def initialPosition(self):
    
        # for i in range(len(self.motors)):
            # self.motors[i].setPosition(0)
            # self.wait(0.5)
        
        self.motors[0].setPosition(0 * self.DPR)
        self.motors[1].setPosition(-45 * self.DPR)
        self.wait(2)
        self.motors[2].setPosition(135 * self.DPR)
        self.wait(2)
        self.motors[3].setPosition(-90 * self.DPR)
        self.wait(2)
        self.motors[4].setPosition(180 * self.DPR)
        self.wait(3)
        
        # for i in range(len(self.fingures_names)):
            # print(type(self.fingers[i][0]))
            # self.fingers[i][0].setTorque(0.1)
            # self.robot.step(self.timeStep)
            # self.wait(2)
    
    def object_detection(self):
        print("int detection thread")
        self.cnt = 0
        while not self.stop_detection:
            self.wait(0.1)
            img = self.cam.getImage()
            filename = os.path.join(self.image_directory, 'test.png')
            self.cam.saveImage(filename,100)
            img = cv2.imread(filename)
            self.height , self.Width, __ = img.shape
            img_center=[int(self.Width/2),int(self.height/2)]
            
            if(self.shw_label in list(self.object_to_localize.keys())):
                self.cnt += 1
                img_instance = self.object_to_localize[self.shw_label][0]
                h, w, _ = img_instance.shape
                
                crop_image = img[(img_center[1] - math.ceil(h/2)):(img_center[1] + math.ceil(h/2)), (img_center[0] - math.ceil(w/2)):(img_center[0] + math.ceil(w/2))]
    
                img_blure = cv2.blur(img,(51,51))
                img_blure[(img_center[1] - math.ceil(h/2)):(img_center[1] + math.ceil(h/2)), (img_center[0] - math.ceil(w/2)):(img_center[0] + math.ceil(w/2))] = img[(img_center[1] - math.ceil(h/2)):(img_center[1] + math.ceil(h/2)), (img_center[0] - math.ceil(w/2)):(img_center[0] + math.ceil(w/2))]
    
                res1 = self.myModel(img_blure, stream=True, verbose = False)
    
                for entity in res1:
                    for box in entity.boxes:
                        conf = math.ceil((box.conf * 100)) / 100
                        if conf >= 0.5:
                            if(self.classes_yolo8[int(box.cls)] == self.shw_label[0:len(self.shw_label)-1]):
                                box_width = box.xyxy[0][2]
                                box_height = box.xyxy[0][3]
                                # Draw bounding box
                                cv2.rectangle(img_blure, (int(box.xyxy[0][0]), int(box.xyxy[0][1])), (int(box.xyxy[0][2]), int(box.xyxy[0][3])), (0, 255, 0), 2)
    
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                x1 = max(0, x1)
                                y1 = max(0, y1)
                                x2 = min(img_blure.shape[1], x2)
                                y2 = min(img_blure.shape[0], y2)
                                object_crop = img_blure[y1:y2, x1:x2]
                                self.object_to_localize[self.shw_label] = [object_crop,[x1,y1,x2,y2],[x1,y1,x2,y2]]
                                rect_center = [int(object_crop.shape[1]/2),int(object_crop.shape[0]/2)]
                                self.alignArm()
                                # if(rect_center[0]!=img_center[0] and len(self.queue)== 0):
                                   
                                    # if(img_center[0]-(rect_center[0]+x1)>0):
                                        #print("left\n")
                                        # self.motor_degree=math.ceil(abs((img_center[0]-(img_center[0]-(rect_center[0]+x1)))/7.111))
                                        # self.man_command +=str(self.motor_degree) 
    
                                    # if(img_center[0]-(rect_center[0]+x1)<0):
                                        #print("right\n")
                                        # self.motor_degree=math.ceil(abs((img_center[0]-(img_center[0]-(rect_center[0]+x1)))/7.111))
                                        # self.man_command +=str(self.motor_degree)
                                
                                    # if(img_center[1]-(rect_center[1]+y1)>0):
                                        #print("up\n")
                                        # self.motor_degree=math.ceil(abs((img_center[1]-(img_center[1]-(rect_center[1]+y1)))/4))
                                        # self.man_command +=str("-")+str(self.motor_degree)
    
                                    # if(img_center[1]-(rect_center[1]+y1)<0):
                                        #print("down\n")
                                        # self.motor_degree=math.ceil(abs((img_center[1]-(img_center[1]-(rect_center[1]+y1)))/4))
                                        # communication_thread.join()
                                        # communication_thread = threading.Thread(target=manipulation)
                                        # communication_thread.start()
                                        # time.sleep(0.1)
                                        # self.man_command +=str("-")+str(self.motor_degree)
                                    # if self.man_command not in self.queue:
                                        # self.queue.append(self.man_command)
                                
                                cv2.putText(img_blure, self.shw_label, (int(box.xyxy[0][0]), int(box.xyxy[0][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                cv2.circle(img_blure,(x1+int(rect_center[0]),y1+int(rect_center[1])),10,(0,250,0))
                                filename = os.path.join(self.image_directory, 'test'+str(self.cnt)+".png")
                                cv2.imwrite(filename, img_blure)
                # # Display the resulting image
                cv2.namedWindow("Resized_Window", cv2.WINDOW_NORMAL) 
                cv2.resizeWindow("Resized_Window", 1080, 600) 
                cv2.imshow('Resized_Window', img_blure)
            else:
                
                res1 = self.myModel(img, stream=True, verbose=False)
                detected_objects = []
                
                for entity in res1:
                    # Confidence
                    count = 0
                    for box in entity.boxes:
                        conf = math.ceil((box.conf * 100)) / 100
                        count += 1
                        if conf >= 0.5:
                            if(not self.shw_label):
                                label = self.classes_yolo8[int(box.cls)]
                                box_width = box.xyxy[0][2]
                                box_height = box.xyxy[0][3]
                                # Draw bounding box
                                cv2.rectangle(img, (int(box.xyxy[0][0]), int(box.xyxy[0][1])), (int(box.xyxy[0][2]), int(box.xyxy[0][3])), (0, 255, 0), 2)
                                # Calculate actual dimensions (you need to calibrate this based on camera properties and object distance)
                                # For example, you can use the pixel width and height of the bounding box and convert them to real-world dimensions
                                # You may need to use camera calibration techniques if you want accurate real-world measurements
                                # Display actual dimensions
                                cv2.putText(img, f'{label}: {box_width} x {box_height}', (int(box.xyxy[0][0]), int(box.xyxy[0][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                # filename = os.path.join(self.image_directory, 'test.png')
                                # cv2.imwrite(filename, img)
                                # return
                                detected_objects.append((label, box.xyxy[0]))
                                if label not in self.detected_labels:
                                    self.detected_labels.append(label)
                                    self.display_thread.join()
                                    self.display_thread = threading.Thread(target=self.print_detected_objects(detected_objects))
                                    self.display_thread.start()
                            if(self.shw_label):
                                print(self.classes_yolo8[int(box.cls)])
                                self.man_command = str()
                                if(self.classes_yolo8[int(box.cls)] == self.shw_label):
                                    
                                    label = self.classes_yolo8[int(box.cls)]
                                    box_width = box.xyxy[0][2]
                                    box_height = box.xyxy[0][3]
                                    # Draw bounding box
                                    cv2.rectangle(img, (int(box.xyxy[0][0]), int(box.xyxy[0][1])), (int(box.xyxy[0][2]), int(box.xyxy[0][3])), (0, 255, 0), 2)
        
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                                    x1 = max(0, x1)
                                    y1 = max(0, y1)
                                    x2 = min(img.shape[1], x2)
                                    y2 = min(img.shape[0], y2)
                                    object_crop = img[y1:y2, x1:x2]
                                    self.object_to_localize[label + str(count)] = [object_crop,[x1,y1,x2,y2]]
                                    rect_center = [int(object_crop.shape[1]/2),int(object_crop.shape[0]/2)]
                                           
                                    # Calculate actual dimensions (you need to calibrate this based on camera properties and object distance)
                                    # For example, you can use the pixel width and height of the bounding box and convert them to real-world dimensions
                                    # You may need to use camera calibration techniques if you want accurate real-world measurements
                                    # Display actual dimensions
                                    cv2.putText(img, f'{label} {count}', (int(box.xyxy[0][0]), int(box.xyxy[0][1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
                                    cv2.circle(img,(x1+int(rect_center[0]),y1+int(rect_center[1])),10,(0,250,0))
        
                                    detected_objects.append((label, box.xyxy[0]))
            # Display image with bounding boxes and dimensions
                
                    cv2.namedWindow("Resized_Window", cv2.WINDOW_NORMAL) 
                    cv2.resizeWindow("Resized_Window", 1080, 600) 
                    self.height , self.Width, __ = img.shape
                    #print(Width," - ",height)
                    #cv2.line(img,(int(Width/2),0),(int(Width/2),height),(0,255,0),3)
                    cv2.circle(img,(int(self.Width/2),int(self.height/2)),10,(0,255,0))
                    cv2.imshow('Resized_Window',img)
                
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()
        print("Out of detection")
        
        
    def print_detected_objects(self,detected_objects):
        for label, _ in detected_objects:
            print(f"Detected: {label}",end=' ')
        print()
        
    def check_input(self):
        print("In input thread")
        flag = True
        while flag:
            self.wait(0.1)
            #print("int = ",random.randint(0,len(self.detected_labels)),"  len = ",len(self.detected_labels))
            if len(self.detected_labels) > 0:
                command = str(self.detected_labels[random.randint(0,len(self.detected_labels) - 1)])
                #print('commad ' + command[0:len(command)-1])
                if command.lower() == 'stop':
                    print("Stopping object detection...")
                    flag = False
                    self.stop_detection = True
                elif command in self.detected_labels and  not self.shw_label:
                    self.shw_label = command
                elif command[0:len(command)-1] in self.detected_labels:
                    self.task_thread = threading.Thread(target=self.show_task)
                    self.task_thread.start()
                elif len(self.object_to_localize.items()) > 0 and not self.aligned:
                    # Export cropped images to output directory
                    label = str(list(self.object_to_localize.keys())[random.randint(0,len(self.object_to_localize.keys()) - 1)])
                    self.shw_label = label
                    self.alignArm()
                    self.aligned = True
                    # filename = os.path.join("C:\\Users\\HP\\Desktop\\Image", f"{label}.jpg")
                    # cv2.imwrite(filename, self.object_to_localize[label])
                    # print(f"Saved cropped image: {filename}")
        print('Ended')
        
    def show_task(self):
        self.shw_label = None
        print('Enter The Task To Perform\n')
        print('1. Push\n')
        print('2. Pull\n')
        print('3. Pick\n')
        print('4. Hold\n')
        print('5. Release\n')
        object_selected = "Hii"#str(input('Enter the task:')).lower()
        if(object_selected == 'push'):
            pass
        elif(object_selected == 'pull'):
            pass
        elif(object_selected == 'pick'):
            pass
        elif(object_selected == 'hold'):
            pass
        elif(object_selected == 'Release'):
            pass
        else:
            object_selected = None
            
    def alignArm(self):
        img_instance = self.object_to_localize[self.shw_label][0]
        x1,y1,x2,y2  = self.object_to_localize[self.shw_label][1]
        
        img_center = [int(self.Width/2),int(self.height/2)]
        img_instance_center = [int(img_instance.shape[1]/2),int(img_instance.shape[0]/2)]
        
        if(img_center[0] - (img_instance_center[0] + x1) > 0):
            self.motor_degree=math.ceil(abs(((img_center[0]-(img_instance_center[0]+x1)))*0.16666666666))
            print("Left")
            pos = self.motors[4].getPositionSensor()
            pos.enable(self.timeStep)
            angle = math.floor(pos.getValue() * self.RTD_MF) - int(self.motor_degree/4.5)
            self.motors[4].setPosition(angle * self.DPR)
           
            
        if(img_center[0] - (img_instance_center[0] + x1) < 0):
            self.motor_degree=math.ceil(abs(((img_center[0]-(img_instance_center[0]+x1)))*0.16666666666))
            print("Right")
            pos = self.motors[4].getPositionSensor()
            pos.enable(self.timeStep)
            angle = math.floor(pos.getValue() * self.RTD_MF) + int(self.motor_degree/4.5)
            self.motors[4].setPosition(angle * self.DPR)
        
        if(img_center[1] - (img_instance_center[1] + y1) > 0):
            print("Up")
            self.motor_degree=math.ceil(abs(((img_center[1]-(img_instance_center[1]+y1)))*0.3))
            pos = self.motors[3].getPositionSensor()
            pos.enable(self.timeStep)
            angle = math.floor(pos.getValue() * self.RTD_MF) - int(self.motor_degree/7)
            self.motors[3].setPosition(angle * self.DPR)
           
            #print("img_cent = ",img_center[0],"ins_cent = ",img_instance_center[0],"x = ",x1,"deg = ",self.motor_degree)
        if(img_center[1] - (img_instance_center[1] + y1) < 0):
            print("Down")
            self.motor_degree=math.ceil(abs(((img_center[1]-(img_instance_center[1]+y1)))*0.3))
            pos = self.motors[3].getPositionSensor()
            pos.enable(self.timeStep)
            angle = math.floor(pos.getValue() * self.RTD_MF) + int(self.motor_degree/7)
            self.motors[3].setPosition(angle * self.DPR)
                
        
        print("Done")

    def manipulate(self):
        
        while True:
            self.wait(0.1)
            if len(self.queue) > 0:
               # print(self.queue.pop())
               pass
        
    def getDistance(self):
        print("Distance")
        while self.robot.step(self.timeStep) != -1:
            print(self.disSensor.getValue())
            if self.disSensor.getValue() <= 3500:
                print("Width = 0", self.getWidth())
                self.stop_detection = True
                self.wait(4)
                # try:
                    # self.alignArm()
                # except:
                    # pass
                    
                pos = self.motors[4].getPositionSensor()
                pos.enable(self.timeStep)
                angle = math.floor(pos.getValue() * self.RTD_MF);
                angle = 180 - angle;
                angle = 90 - angle;
                angle += 7
                self.motors[4].setPosition(angle * self.DPR)
                
                
                # Align Arm
                
                # pos = self.motors[1].getPositionSensor();
                # pos.enable(self.timeStep)
                # angle = math.floor(pos.getValue() * self.RTD_MF)
                # angle -= 30
                # self.motors[1].detPosition(angle * self.DPR)
                pos = self.motors[2].getPositionSensor()
                pos.enable(self.timeStep)
                angle =math.floor(pos.getValue() * self.RTD_MF) - 25;
                self.motors[2].setPosition(angle * self.DPR)
                
                
                pos = self.motors[3].getPositionSensor()
                pos.enable(self.timeStep)
                angle =math.floor(pos.getValue() * self.RTD_MF) + 25;
                self.motors[3].setPosition(angle * self.DPR)
                
                pos = self.motors[1].getPositionSensor()
                pos.enable(self.timeStep)
                angle =math.floor(pos.getValue() * self.RTD_MF) + 5;
                self.motors[1].setPosition(angle * self.DPR)
                
                self.wait(0.5)
                
                self.fingers[0][0].setPosition(0.5)
                self.fingers[1][0].setPosition(0.5)
                self.fingers[2][0].setPosition(0.5)
                
                self.wait(0.3)
                
                pos = self.motors[2].getPositionSensor()
                pos.enable(self.timeStep)
                angle =math.floor(pos.getValue() * self.RTD_MF) - 25;
                self.motors[2].setPosition(angle * self.DPR)
                
                
                return
                current_position = 0
                prev = 0# You can adjust this value based on how quickly you want to close the gripper
        
                # Gradually close the gripper until the threshold is reached
                for i in range(len(self.fingers)):
                    prev = current_position
                    # Get current motor position
                    current_position =self.fingers[0][i+1].getPositionSensor().getValue()
                    print(current_position)
                    
                    # Reduce the angle by the increment
                    new_position = current_position + 0.01
                    
                    # Set the new position for the motor
                    self.fingers[0][i+1].setPosition(new_position * self.DPR)
                    
                    current_position =self.fingers[1][i+1].getPositionSensor().getValue()
                    print(current_position)
                    
                    # Reduce the angle by the increment
                    new_position = current_position + 0.01
                    
                    # Set the new position for the motor
                    self.fingers[0][i+1].setPosition(new_position * self.DPR)
                    
                    current_position =self.fingers[2][i+1].getPositionSensor().getValue()
                    print(current_position)
                    
                    # Reduce the angle by the increment
                    new_position = current_position + 0.01
                    
                    # Set the new position for the motor
                    self.fingers[0][i+1].setPosition(new_position * self.DPR)
                    
                    if prev == self.fingers[2][i+1].getPositionSensor().getValue():
                        break
                
                return
            else:
                
                pos = self.motors[2].getPositionSensor()
                pos.enable(self.timeStep)
                angle = math.floor(pos.getValue() * self.RTD_MF);
                angle -= 1
                self.motors[2].setPosition(angle * self.DPR)
                
                pos = self.motors[1].getPositionSensor()
                pos.enable(self.timeStep)
                angle = math.floor(pos.getValue() * self.RTD_MF);
                angle += 1
                self.motors[1].setPosition(angle * self.DPR)                
                
               
                # try:
                    # self.alignArm()
                # except:
                    # pass
                # pos = self.motors[3].getPositionSensor()
                # pos.enable(self.timeStep)
                # angle = math.floor(pos.getValue() * self.RTD_MF);
                # angle += 1
                # self.motors[3].setPosition(angle * self.DPR)
                # self.robot.step(self.timeStep)
        
        # set hand to grab
        self.robot.step(self.timeStep)
        
    def getWidth(self):
        pixels = self.object_to_localize[self.shw_label][0].shape[1]
        x1,y1,x2,y2 = self.object_to_localize[self.shw_label][1]
        print("--*",x2-x1,"*--")
        return (pixels * self.WPP) * 100
controller = armController()
controller.initialPosition()


controller.detection_thread = threading.Thread(target = controller.object_detection)
controller.input_thread = threading.Thread(target=controller.check_input)
controller.display_thread = threading.Thread(target=controller.print_detected_objects(set()))
controller.communication_thread = threading.Thread(target=controller.manipulate)
controller.dit_thread = threading.Thread(target=controller.getDistance)



controller.detection_thread.start()
controller.input_thread.start()
controller.display_thread.start()
controller.dit_thread.start()
controller.communication_thread.start()