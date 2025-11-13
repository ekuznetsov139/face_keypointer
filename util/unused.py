torso_tags=[
"shoulder",
"elbow",
"wrist",
"hip",
"knee",
"ankle",
]

head_keypoints = [
 "brow_r",
 "brow_l",
 "brow_inner_l",
 "brow_inner_r",
 "brow_center",
 "brow_outer_l",
 "brow_outer_r",
 "nose_bridge",
 "nose_tip",
 "nose_low",
 "nose_l",
 "nose_r",
 "eye_outer_r",
 "eye_inner_r",
 "eye_inner_l",
 "eye_outer_l",
 "lip_r",
 "lip_top",
 "lip_l",
 "lip_bot",
 "lip_top_inner",
 "lip_bot_inner",
 "chin_low",
 "chin_front",
 "chin_dip",
 "menton",
]


#from mediapipe import solutions
#from mediapipe.framework.formats import landmark_pb2

def draw_landmarks_on_image(rgb_image, detection_result):
  pose_landmarks_list = detection_result.pose_landmarks
  annotated_image = np.copy(rgb_image)

  # Loop through the detected poses to visualize.
  for idx in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[idx]

    # Draw the pose landmarks.
    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    pose_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
      annotated_image,
      pose_landmarks_proto,
      solutions.pose.POSE_CONNECTIONS,
      solutions.drawing_styles.get_default_pose_landmarks_style())
  return annotated_image

def bounding_box(v):
    return min([x[0] for x in v]), max([x[0] for x in v]), min([x[1] for x in v]), max([x[1] for x in v])

def corners(v):
    return ((v[0],v[2]), (v[1],v[2]), (v[0],v[3]), (v[1],v[3]))

def is_inside(c,b):
    return c[0]>=b[0] and c[0]<=b[1] and c[1]>=b[2] and c[1]<=b[3]

def is_intersect(x1, x2):
    c1 = corners(x1)
    c2 = corners(x2)
    return any([is_inside(t,x2) for t in c1]) or any([is_inside(t,x1) for t in c2])

def join_box(x1, x2):
    return min(x1[0],x2[0]), max(x1[1],x2[1]), min(x1[2],x2[2]), max(x1[3],x2[3])


def pad_to_rect(image, target_size=(192,256)):
    h, w = image.shape[:2]
    ar = float(target_size[0])/float(target_size[1])
    #print("Target AR:", ar, "Actual AR:", float(w)/float(h))
    if float(w)/float(h) < ar:
        w_ = int(h*ar)
        y_pad = 0
        x_pad = (w_-w)//2
        w = w_
    else:
        h_ = int(w/ar)
        y_pad = (h_-h)//2
        x_pad = 0
        h = h_
    #print(x_pad, y_pad)
    padded_image = cv.copyMakeBorder(image, y_pad, y_pad, x_pad, x_pad, cv.BORDER_CONSTANT, value=(0, 0, 0))
    resized_image = cv.resize(padded_image, target_size)
    return resized_image, (x_pad, y_pad, float(target_size[0])/padded_image.shape[1], float(target_size[1])/padded_image.shape[0])

# "/media/aidev/RAID/Video/Candids/KVR-2023-06-28-15-34-27.mp4"



def single_image_search_alphapose(i, input_image, pose_model, dev, cfg):
    heatmap_to_coord = get_func_heatmap_to_coord(cfg)
    eval_joints = [*range(0,136)]
    norm_type = cfg.LOSS.get('NORM_TYPE', None)
    hm_size = cfg.DATA_PRESET.HEATMAP_SIZE
    face_hand_num = 110

    # This particular alphapose model operates natively on (192,256) images (portrait orientation), and produces (48,64) heatmaps.
    image, crop = pad_to_rect(input_image, target_size=(192,256))
    #x = cv.cvtColor(x, cv.COLOR_BGR2RGB)
    x = torch.from_numpy(image).float().to(dev) / 255.0
    x = x.permute(2, 0, 1).unsqueeze(0)
    #print("x", x.shape)
    #gsc = cv.resize(images[i], (images[i].shape[1]//4, images[i].shape[0]//4)).astype(np.float32)
    #gsc = image.astype(np.float32)
    #gsc = (gsc[:,:,0]+gsc[:,:,1]+gsc[:,:,2])/(3.*256.)
    #gsc = np.stack([gsc,gsc,gsc],axis=2)
    bbox = (0, 0, image.shape[1], image.shape[0])
    with torch.no_grad():
        pred = pose_model(x)
        hm_data = pred
        for j in range(hm_data.shape[0]):
            if isinstance(heatmap_to_coord, list):
                pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord[0](
                    hm_data[0][eval_joints[:-face_hand_num]], bbox, hm_shape=hm_size, norm_type=norm_type)
                pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord[1](
                    hm_data[0][eval_joints[-face_hand_num:]], bbox, hm_shape=hm_size, norm_type=norm_type)
                pose_coord = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
                pose_score = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)
            else:
                pose_coord, pose_score = heatmap_to_coord(hm_data[i][eval_joints], bbox, hm_shape=hm_size, norm_type=norm_type)

            for k in alphapose_ids:
                if isinstance(k, int):
                    if pose_score[k]<0.1:
                        continue
                    x,y = pose_coord[k]
                    weight = pose_score[k]
                else:
                    if any([pose_score[kk]<0.1 for kk in k]):
                        continue
                    x=sum([pose_coord[kk][0] for kk in k])/len(k)
                    y=sum([pose_coord[kk][1] for kk in k])/len(k)
                    weight = sum([pose_score[kk] for kk in k])/len(k)
                x = (x/crop[2])-crop[0]
                y = (y/crop[3])-crop[1]
                data[alphapose_ids[k]] = (int(x),int(y), weight)
    return data



class video_frame_source:
    def __init__(self, v):
        self.vc=cv.VideoCapture(v)
        if not self.vc.isOpened():
            print("Could not open video file", v)
            exit(0)
    def read(self):
        return vc.read()

class image_sequence_frame_source:
    def __init__(self, v):
        self.frames = v
        self.pos = 0

    def read(self):
        if self.pos>=len(self.frames):
            return None, None
        image = cv.imread(self.frames[self.pos])
        self.pos += 1
        return True, image




#mp_holistic = mp.solutions.holistic
#mp_drawing = mp.solutions.drawing_utils

# Initialize the model
pose_options = mp.tasks.BaseOptions(model_asset_path='pose_landmarker.task', delegate=mp.tasks.BaseOptions.Delegate.GPU)
pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=pose_options,
    output_segmentation_masks=True,
    num_poses=5)
pose_detector = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)
pose_detector2 = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)
#face_detector = None

face_options = mp.tasks.BaseOptions(model_asset_path='face_landmarker.task', delegate=mp.tasks.BaseOptions.Delegate.GPU)
face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=face_options,
    num_faces=5)
face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(face_options)
face_detector2 = mp.tasks.vision.FaceLandmarker.create_from_options(face_options)

def autotag_one_frame(image, pose_detector, face_detector, rot):
    #print(image.shape, image.strides)
    mpi = mp.Image(mp.ImageFormat.SRGB,image)
    boxes = []

    pose_detection_result = pose_detector.detect(mpi)
    #annotated_image = np.copy(image)
    ff = None
    face_detection_result = face_detector.detect(mpi)
    if len(pose_detection_result.pose_landmarks) or len(face_detection_result.face_landmarks):
        print("Pose detector:", len(pose_detection_result.pose_landmarks), "face detector:", len(face_detection_result.face_landmarks))

    for p in pose_detection_result.pose_landmarks:
        #ff = p[:11]
        ff = [(t.x, t.y) for t in p[:11]]
        box = bounding_box(ff)
        presence = [x.presence for x in p[:11]]
        presence.sort()
        median_visibility = presence[5]
        if box[1]-box[0]<0.25 or box[3]-box[2]<0.25: # if it's small, we should see at least one elbow and one wrist
            if p[13].visibility<0.8 and p[14].visibility<0.8:
                print("Rejecting - elbow visibility", p[13].visibility, p[14].visibility)
                continue
            if p[15].visibility<0.8 and p[16].visibility<0.8:
                print("Rejecting - wrist visibility", p[15].visibility, p[16].visibility)
                continue

        if median_visibility>0.99: # it is often 0.99 even if there's no actual face there
            boxes.append(box)
        else:
            print("Rejecting: median face presence", median_visibility)
            #for j in range(len(p)):
            #    print(j, p[j].visibility, p[j].presence)
        #print("median_visibility", median_visibility)
        #print(box, face)
    
    for face in face_detection_result.face_landmarks:
        box = bounding_box([(a.x, a.y) for a in face])
        boxes.append(box)
    if len(boxes)==0:
        return [], None

    # sanity-check
    boxes = [x for x in boxes if (x[1]-x[0])*image.shape[1]>=50. and (x[3]-x[2])*image.shape[0]>=50.]
    boxes = [x for x in boxes if (x[1]-x[0])*image.shape[1]>=150. or (x[3]-x[2])*image.shape[0]>=150.]
    if len(boxes)==0:
        print("Rejecting (too small)")

    print("Orientation", rot, ": ", len(boxes))

    if rot==1:
        ff = [(1-x[1], x[0]) for x in ff]
        boxes = [(1-x[3], 1-x[2], x[0], x[1]) for x in boxes]
    elif rot==2:
        ff = [(1-x[0], 1-x[1]) for x in ff]
        boxes = [(1-x[1], 1-x[0], 1-x[3], 1-x[2]) for x in boxes]
    elif rot==3:
        ff = [(x[1], 1-x[0]) for x in ff]
        boxes = [(x[2], x[3], 1-x[1], 1-x[0]) for x in boxes]

    return boxes, ff

    # we possibly have multiple boxes, some of which overlap
    new_boxes = []
    for i in boxes:
        b = i
        for j in boxes:
            if is_intersect(b, j):
                b = join_box(b, j)
        new_boxes.append(b)
    return list(set(new_boxes))
    #print(len(boxes), "=>", len(boxes2))
    #boxes = boxes2


def autotag_mediapipe_video(v):
    vc=cv.VideoCapture(v)
    if not vc.isOpened():
        print("Could not open video file", v)
        exit(0)
        return []

    flags = []

    frame_num = 0
    while True:
        ret, image = vc.read()
        frame_num += 1
        if not ret:
            break

        ss = image[::4, ::4, :]
        ss = ss.astype(np.float32)
        ss = (ss[:,:,0]+ss[:,:,1]+ss[:,:,2])/3.
        dynamic_range=(np.min(ss), np.max(ss))
        if dynamic_range[1]-dynamic_range[0]<16:
            continue

        p98 = np.percentile(ss,98)
        #print(dynamic_range, p98)
        if p98 < 8:
            continue
        if p98 < 32: # underexposed
            dynamic_range = (dynamic_range[0], p98*2)

        ref_image=np.copy(image)

        image = image.astype(np.float32)
        """
        print(dynamic_range, np.median(ss))
        if dynamic_range[1]>254: # overexposed?
            if np.median(ss)>254: # definitely overexposed
                image = np.power(image/255., 3.0) * 255.
                dynamic_range = ((dynamic_range[0]/255.)**3, dynamic_range[1])
        """
        image = (image - dynamic_range[0]) / (dynamic_range[1] - dynamic_range[0])
        image = np.maximum(0.0, np.minimum(image*255, 255.)).astype(np.uint8)
        print(frame_num)
        boxes, face = autotag_one_frame(image, pose_detector, face_detector, 0)
        boxes2, face2 = autotag_one_frame(np.copy(np.rot90(image, 1, axes=(0,1)), order='C'), pose_detector, face_detector, 1)
        boxes3, face3 = autotag_one_frame(np.copy(np.rot90(image, 2, axes=(0,1)), order='C'), pose_detector, face_detector, 2)
        boxes4, face4 = autotag_one_frame(np.copy(np.rot90(image, 3, axes=(0,1)), order='C'), pose_detector, face_detector, 3)
        if len(boxes)==0 and len(boxes2)>0:
            boxes, face = boxes2, face2
        if len(boxes)==0 and len(boxes3)>0:
            boxes, face = boxes3, face3
        if len(boxes)==0 and len(boxes4)>0:
            boxes, face = boxes4, face4
        annotated_image = np.copy(image)
        if len(boxes)>0:
            for box in boxes:
                box = (int(box[0]*image.shape[1]), int(box[1]*image.shape[1]), int(box[2]*image.shape[0]), int(box[3]*image.shape[0]))
                w = box[1] - box[0]
                h = box[3] - box[2]
                padded_box = (max(0,box[0]-w//4), min(image.shape[1], box[1]+w//4), max(0,box[2]-h//4), min(image.shape[0], box[3]+h//4))
                draw_bounding_box(annotated_image, box)
                sh1, sh2 = get_sharpness(image[padded_box[2]:padded_box[3], padded_box[0]:padded_box[1]])
                # sh1: out-of-focus sharpness
                # sh2: motion blur sharpness
                if sh1<0.15 or sh2<0.10:
                    continue
            if face is not None:
                for kp in face:
                    x = int(kp[0]*image.shape[1])
                    y = int(kp[1]*image.shape[0])
                    annotated_image[y:y+8, x:x+8, :] = 255
            scale_factor = min(5120./image.shape[1], 1400./image.shape[0])
            #cv.imshow("Aligner", cv.resize(ref_image, (int(annotated_image.shape[1]*scale_factor),int(annotated_image.shape[0]*scale_factor))))
            #cv.waitKey(-1)
            cv.imshow("Aligner", cv.resize(annotated_image, (int(annotated_image.shape[1]*scale_factor),int(annotated_image.shape[0]*scale_factor))))
            print("Press...")
            cv.waitKey(-1)
        flags.append(len(boxes)>0)
    return flags

def autotag_mediapipe(images):
    #holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5, refine_face_landmarks=True)
    #data = {}
    flags = [False]*len(images)

    for k in range(len(images)):
        boxes = autotag_one_frame(images[k], pose_detector, face_detector)
        flags[k] = (len(boxes)>0)
        """
        if len(boxes)>0:
            annotated_image = np.copy(images[k])
            for box in boxes:
                box = (int(box[0]*image.shape[1]), int(box[1]*image.shape[1]), int(box[2]*image.shape[0]), int(box[3]*image.shape[0]))
                draw_bounding_box(annotated_image, box)
        """

        #found_bodies=
        #print(len(detection_result.pose_landmarks))
        #annotated_image = draw_landmarks_on_image(image, detection_result)
        #cv.imshow("Aligner", cv.resize(annotated_image, (annotated_image.shape[1]//4,annotated_image.shape[0]//4)))
        #cv.waitKey(-1)
        """
        #image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        #image_rgb, padding = pad_to_square(image, resize=False)

        # Process the image
        results = holistic.process(image_rgb)
        # iterate through results.face_landmarks
        for landmarks,id_map in ((results.face_landmarks,mediapipe_to_face_dict), (results.pose_landmarks, mediapipe_to_pose_dict)): 
            if landmarks is not None:
                for key in id_map:
                    if isinstance(key, int):
                        x=(int(image_rgb.shape[1]*landmarks.landmark[key].x-padding[0]))
                        y=(int(image_rgb.shape[0]*landmarks.landmark[key].y-padding[1]))
                        print("mediapipe", id_map[key],k, landmarks.landmark[key])
                    else:
                        xs = [landmarks.landmark[t].x for t in key]
                        ys = [landmarks.landmark[t].y for t in key]
                        x=(int(image_rgb.shape[1]*np.mean(xs)-padding[0]))
                        y=(int(image_rgb.shape[0]*np.mean(ys)-padding[1]))
                    data[(id_map[key],k)]=(x,y)
        """
    return flags

path = "/share/blender/reference photos/blue/"
images = os.listdir(path)
images = [os.path.join(path,x) for x in images if x.endswith(".jpg") or x.endswith(".png")]
