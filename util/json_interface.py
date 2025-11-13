import sys
import json
import pickle
import autograd
from autograd import numpy as np
import math
from . import common, alphapose_interface
from .common import base_character_view
import PIL.Image

#np_keypoints = None

def rot90(x,y,w,h,rot, mode=0):
    if mode==0:
        if rot==0:
            return x,y
        if rot==1:
            return h-y, x
        if rot==2:
            return w-x, h-y
        return y, w-x
    else:
        if rot==0:
            return x,y
        if rot==1:
            return w-y, x
        if rot==2:
            return w-x, h-y
        return y, h-x

torso_kps = ['chest_top', 'rib_base_l','rib_base_r','rib_center','rib_low','neck_base_l','neck_base_r', 'spine_top','spine_2', 'armpit_l', 'armpit_r', 'skull_pivot', 'coccyx']

other_kps = ['shoulder_l','shoulder_r', 'shoulder_top_l', 'shoulder_top_r', 'hip_l','hip_r', 'navel', 'groin', 'boob_l', 'boob_r', 'ankle_r', 'ankle_l', 'knee_r', 'knee_l', 'elbow_l', 'elbow_r', 'wrist_l', 'wrist_r', 'hip_outer_l', 'hip_outer_r', 'butt_l', 'butt_r']

ignored_kps = ['nose_tip_rough', 'eye_top_l','eye_bot_l','eye_top_r','eye_bot_r', 'eye_r', 'eye_l']

def mirror_observations(observations, frames):
    N = len(frames)
    #global observations, frames, head_pos, torso_pos
    observations2 = []
    for k in observations:
        observations2.append(k[:])
    #frames2 = frames[:]
    #for k in range(len(frames)):
    #    frames2.append(frames[k][:])
    #pos, rot = mirror_camera(head_pos[k])
    #head_pos = np.concatenate([head_pos, np.concatenate([pos,rot], axis=0).reshape([1,6])], axis=0)
    #pos, rot = mirror_camera(torso_pos[k])
    #torso_pos = np.concatenate([torso_pos, np.concatenate([pos,rot], axis=0).reshape([1,6])], axis=0)
    #frames2[-1][3:6] = pos
    #frames2[-1][6:9] = rot

    #print(frames)
    for k in range(len(observations)):
        j = 1
        if len(observations[k])<=3:
            continue
        #print(observations[k])
        if observations[k][0].startswith("env_"):
            continue
        xsym = "_x0" in observations[k][0] 
        if isinstance(observations[k][j], list):
            xsym = xsym or ('x0' in observations[k][j])
            j += 1

        if xsym:
            while j+3<=len(observations[k]):
                #print(k, j, len(observations[k]), observations[k][j], len(frames))
                observations2[k].extend((observations[k][j]+N, frames[observations[k][j]][1]-observations[k][j+1], observations[k][j+2]))
                j += 3
        else:
            dual = None
            if observations[k][0][-2:].lower()!='_l' and observations[k][0][-2:].lower()!='_r':
                continue
            dual_name = observations[k][0][:-1].lower() + ('l' if observations[k][0][-1].lower()=='r' else 'r')
            for m in range(len(observations2)):
                if observations2[m][0].lower() == dual_name:
                    dual = m
                    break
            if dual is None:
                #print("WARNING: did not find dual for", observations[k][0])
                observations2.append([dual_name])
                if isinstance(observations[k][j], list):
                    observations2[-1].append(observations[k][j])
                dual = len(observations2)-1
                #continue
                #exit(0)
            while j+3<=len(observations[k]):
                #print(k, j, dual, observations[k][j])
                observations2[dual].extend((observations[k][j]+N, frames[observations[k][j]][1]-observations[k][j+1], observations[k][j+2]))
                j += 3
    #frames = frames2
    return observations2

class HumanTrack:
    cfg: dict
    files: list
    data: list
    path:str
    sensor: tuple[int, int]
    vectors: dict
    vector_estimates: dict
    boxes: dict
    weights: dict
    contours: dict
    np_rows: list[int]
    tags: list[str]
    rotations: list[int]
    induced_rotations: list[int]
    fn: str
    predictions: dict
    head: list
    torso: list

    def __init__(self):
        self.tagger_mode = False
        pass

    def get_weight(self, name, frame, debug=False):
        if debug:
            print(f"get_weight {name} {frame}", len(self.files))
        if frame >= len(self.files):
            frame -= len(self.files)
            if (name[-2:]=='_l' or name[-2:]=='_r'):
                name = name[:-1] + ('r' if name[-1]=='l' else 'l')
            if debug:
                print("=>", name, frame)

        # Crude v1 adjustment for open mouth/lips.
        #if not self.tagger_mode:
        #    if frame<len(self.tags) and ('mouth_open' in self.tags[frame]) and name in ('chin_dip','chin_front','chin_low','menton','lip_bot','lip_l','lip_r'):
        #        return 0.05
        #    if frame<len(self.tags) and ('lips_open' in self.tags[frame]) and name in ('lip_top','lip_bot','chin_dip'):
        #        return 0.05
        if len(self.np_rows) > 0 and (name in self.dump_schema_keypoints_v2) and (self.np_rows[frame] >= 0):
            # This is one of the numpy-tracked keypoints.
            return self.np_keypoints[self.np_rows[frame], self.dump_schema_keypoints_v2.index(name), 2]
        elif frame<len(self.files) and name in self.weights and frame<len(self.weights[name]):
            assert self.weights[name][frame]>=0 and self.weights[name][frame]<=2
            return [1.0, 0.3, 0.1][self.weights[name][frame]]
        else:
            return 1.0

    def set_weight(self, name, frame, weight):
        if len(self.np_rows) > 0 and (name in self.dump_schema_keypoints_v2) and (self.np_rows[frame] >= 0):
            # This is one of the numpy-tracked keypoints. The corresponding weight is in row = np_keypoints[self.np_rows[frame], self.dump_schema_keypoints_v2.index(name), 2]
            #print(f"Setting weight of {name} {frame} to {weight} (np_keypoints)")
            self.np_keypoints[self.np_rows[frame], self.dump_schema_keypoints_v2.index(name), 2] = weight
        else:
            assert frame<len(self.files)
            #print(f"Setting weight of {name} {frame} to {weight} (old style dict)")
            if not (name in self.weights):
                self.weights[name] = []
            if frame>=len(self.weights[name]):
                if weight == 0.0:
                    return
                self.weights[name].extend([0]*(frame-len(self.weights[name])+1))
            #assert self.weights[name][frame]>=0 and self.weights[name][frame]<=2
            if weight < 0.2:
                i_weight = 2
            elif weight < 0.6:
                i_weight = 1
            else:
                i_weight = 0
            self.weights[name][frame] = i_weight

    def add_keypoint(self, name):
        if name in self.keypoint_names:
            print("ERROR: keypoint", name, "already present")
            return
        self.keypoint_names.append(name)
        self.data.append([name])

    def remove_observation(self, name, frame):
        if len(self.np_rows) > 0 and (name in self.dump_schema_keypoints_v2) and (self.np_rows[frame] >= 0):
            self.np_keypoints[self.np_rows[frame], self.dump_schema_keypoints_v2.index(name), 2] = 0.0
            return

        pos=1
        id = self.keypoint_names.index(name)
        if isinstance(self.data[id][1], list):
            pos=2
        for j in range(pos, len(self.data[id]), 3):
            if self.data[id][j]==frame:
                self.data[id] = self.data[id][:j] + self.data[id][j+3:]
                return

    def set_pixel(self, name, frame, px):
        if not name in self.keypoint_names:
            #print("ERROR: unknown keypoint", name)
            return
        if frame<0 or frame>=len(self.files):
            #print("ERROR: invalid frame", frame)
            return

        self.observation_data[(name,frame)] = px
        pos=1
        id = self.keypoint_names.index(name)
        if len(self.data[id])>1 and isinstance(self.data[id][1], list):
            pos=2
        for j in range(pos, len(self.data[id]), 3):
            if self.data[id][j]==frame:
                self.data[id][j+1]=px[0]
                self.data[id][j+2]=px[1]
                return
        self.data[id].extend((frame, px[0], px[1]))

    def load(self, fn):
        if not fn.endswith(".json"):
            fn += ".json"
        self.fn = fn
        fp=open(fn, "r")
        cfg = json.load(fp)
        fp.close()
        files = cfg['files']

        for j in range(len(files)):
            if 'KVR' in files[j][0]:
                files[j][3] = 1.33
        self.files = files
        data = cfg.get('data',[])
        self.path = cfg['path']
        self.sensor = cfg['sensor']
        self.vectors = cfg.get('vectors',{})
        self.vector_estimates = cfg.get('vector_estimates',{})
        self.boxes = cfg.get('boxes',{})
        self.weights = cfg.get('weights',{})
        self.head_pos = cfg.get('head_pos',[])
        self.torso_pos = cfg.get('torso_pos',[])
        self.np_rows = cfg.get("np_rows",{})
        self.tags = cfg.get('tags',[])
        self.keypoints = cfg.get('keypoints',{})

        if 'generated' in fn:
            self.tags = ["face"]*len(self.files)

        if len(self.head_pos)>0 and len(self.head_pos) < len(self.files):
            self.head_pos = np.array(self.head_pos)
            self.head_pos = np.concatenate([self.head_pos, np.random.random([len(self.files)-self.head_pos.shape[0], 6])], axis=0)
        if len(self.torso_pos)>0 and len(self.torso_pos) < len(self.files):
            self.torso_pos = np.array(self.torso_pos)
            self.torso_pos = np.concatenate([self.torso_pos, np.random.random([len(self.files)-self.torso_pos.shape[0], 6])], axis=0)

        while len(self.tags)<len(files):
            self.tags.append("")

        self.rotations = [0]*len(files)
        self.induced_rotations = [0]*len(files)
        self.np_keypoints = None
        self.np_char_infos = None
        if len(self.np_rows) > 0:
            #new_findings = (dump_schema_keypoints_v2, dump_schema_char_info_v2, findings)
            #pickle.dump(new_findings, open("found_faces_v2.pickle", "wb"))
            #np.save("found_faces_keypoints_v2.npy", new_keypoints)
            #np.save("found_faces_char_infos_v2.npy", new_char_infos)
            #global np_keypoints, np_char_infos
            self.dump_schema_keypoints_v2, self.dump_schema_char_info_v2, _ = pickle.load(open("found_faces_v2.pickle","rb"))
            self.np_keypoints = np.load("found_faces_keypoints_v2.npy")
            self.np_char_infos = np.load("found_faces_char_infos_v2.npy")
            common.np_char_infos = self.np_char_infos
            common.base_character_view_col_id = 14+alphapose_interface.dump_schema_char_info.index('id')
            common.base_character_view_col_frame_num = 14+alphapose_interface.dump_schema_char_info.index('frame_num')

            assert self.np_keypoints.shape[1] == len(self.dump_schema_keypoints_v2)
            data2 = {x:[] for x in self.dump_schema_keypoints_v2}

            #for j in range(len(self.dump_schema_keypoints_v2)):
            #    self.weights[self.dump_schema_keypoints_v2[j]] = [None]*len(files)

            for k in range(len(self.np_rows)):
                if self.np_rows[k] >= 0:
                    row = self.np_keypoints[self.np_rows[k]]

                    #print(np_char_infos[np_rows[k]])
                    self.rotations[k] = int(self.np_char_infos[self.np_rows[k], 14+self.dump_schema_char_info_v2.index('rot')])

                    #if self.rotations[k]==0:
                    if True:
                        trans = self.np_char_infos[self.np_rows[k], 8:14].reshape([2,3])
                        rot = math.atan2(trans[0,1], trans[0,0])
                        #if k==0:
                        #    print(trans, rot)
                        rot = int(math.floor((rot/(math.pi/2.) + 4.5)))
                        rot = (4-rot) % 4
                        self.induced_rotations[k] = rot
                        if rot & 1:
                            self.files[k][1], self.files[k][2] = self.files[k][2], self.files[k][1]

                    #print(k, self.rotations[k], self.induced_rotations[k])
                    # Set rotations[k] to rot and rotate keypoints
                    for j in range(len(self.dump_schema_keypoints_v2)):
                        #if self.dump_schema_keypoints_v2[j]=='nose_tip_rough':
                        #    continue
                        x, y = row[j,:2]
                        if row[j,2]==0.0:
                            #if x>0 and y>0:
                            #    row[j,2] = 0.15
                            #else:
                            continue

                        #if self.rotations[k]==0 and self.induced_rotations[k]!=0:
                        if self.induced_rotations[k]!=0:
                            x, y = rot90(x, y, self.sensor[0], self.sensor[1], self.induced_rotations[k])

                        data2[self.dump_schema_keypoints_v2[j]].extend([k, x, y])
                        #self.weights[self.dump_schema_keypoints_v2[j]][k] = 1 if row[j,2]>0.5 else (2 if row[j,2]>0.1 else 3)

            for k in data2:
                if len(data2[k])>0:
                    for m in range(len(data)):
                        if data[m][0]==k: # The same keypoint is present both in raw JSON and in the numpy array.
                            # This happens when we have a mixed JSON, where some frames come from the autotagged videos (the have nonnegative np_rows)
                            # and others are fully hand-tagged.
                            # We need to merge the two entries.
                            data[m].extend(data2[k])
                            break
                    else:
                        data.append([k] + data2[k])

        self.flags = {}
        self.name_set = set({})

        for x in range(len(data)):
            name = data[x][0]
            has_flags = isinstance(data[x][1], list)
            flags = data[x][1] if has_flags else []
            tail = data[x][(2 if has_flags else 1):]

            filtered_tail = []
            for j in range(0, len(tail), 3):
                if tail[j]<len(self.files):
                    filtered_tail.extend(tail[j:j+3])
            tail = filtered_tail

            #flags = ['w0'] if ('w0' in flags) else []
            for frag in ['_x0','_y0','_z0','_x1','_y1','_z1']:
                if frag in name:
                    flags.append(frag[1:])
                    name = name.replace(frag,'')

            if not (name in self.name_set):
                self.name_set.add(name)
            else:
                j = 1
                while name+str(j) in self.name_set:
                    j+=1
                name += str(j)

            flags = set(flags)
            if name=='nose_low':
                flags.add('x0')
                flags.add('y0')
                flags.add('z0')

            if name in ['nose_low','chin_front','chin_dip','chin_low','chin_base','menton','nose_tip','nose_bridge','brow_center','spine_top','spine_2',
                        'skull_back','skull_pivot','coccyx', 'skull_top', 'skull_base','rib_center','rib_low','navel','groin','lip_top','lip_bot','lip_top_inner','lip_bot_inner',
                        'forehead_center', 'forehead_top', 'hair_center']:
                flags.add('x0')
            flags = list(flags)
            self.flags[name] = flags
            #print(x, name, flags)
            if len(flags)>0:
                data[x] = [name,flags] + tail
            else:
                data[x] = [name] + tail
        self.data = data

        # For now, simply throw away any vector information for keypoints with duplicate names after renaming
        #vectors = {x:vectors[x] for x in vectors if x in name_set}
        #for x in vectors:
        #    vectors[x] = {y:vectors[x][y] for y in vectors[x] if y in name_set}
        #print("Filtered vectors", vectors)

        if not 'predictions' in cfg:
            self.predictions = {}
        else:
            self.predictions = {x:cfg['predictions'][x] for x in cfg['predictions']}

        self.cfg = cfg
        self.z_scale = cfg.get('z_scale', 1.0)

        #observations = data
        #excluded = [x for x in observations if x[0][0]=='_']
        #observations = [x for x in observations if x[0][0]!='_']

        self.keypoint_names = [x[0] for x in data]
        """
        for x in range(len(observations)):
            name = observations[x][0]
            has_flags = isinstance(observations[x][1],list)
            flags = observations[x][1] if has_flags else []
            tail = observations[x][(2 if has_flags else 1):]

            filtered_tail = []
            for j in range(0, len(tail), 3):
                if tail[j]<len(self.files):
                    filtered_tail.extend(tail[j:j+3])
            tail = filtered_tail
            flags = ['w0'] if ('w0' in flags) else []
            for frag in ['_x0','_y0','_z0','_x1','_y1','_z1']:
                if frag in name:
                    #flags.append(frag[1:])
                    name = name.replace(frag,'')

            flags = set(flags)
            if name=='nose_low':
                flags.add('x0')
                flags.add('y0')
                flags.add('z0')

            if name in ['nose_low','chin_front','chin_dip','chin_low','chin_base','menton','nose_tip',
                'nose_bridge','brow_center', 'spine_top','spine_2', 'rib_center', 'rib_low','lip_top','lip_bot',
                'lip_top_inner','lip_bot_inner','skull_base','navel','groin']:
                flags.add('x0')
            #if name.startswith('eye_outer'):
            #    flags.append('y1')
            flags = list(flags)
            if len(flags)>0:
                observations[x] = [name,flags] + tail
            else:
                observations[x] = [name] + tail
        """
        self.data = mirror_observations(self.data, self.files)

        # regenerate because some keypoint names may have been created by mirroring
        self.keypoint_names = [x[0] for x in self.data]
        for kp in self.keypoint_names:
            if not (kp in self.flags):
                #print("Adding flags for", kp)
                self.flags[kp] = self.flags[kp[:-2] + ('_l' if kp[-1]=='r' else '_r')]

        self.np_frames = np.array([x[1:4] for x in self.files])

        self.gen_observation_data()

        self.head_support = np.zeros([len(self.files)],dtype=int)
        self.torso_support = np.zeros([len(self.files)],dtype=int)
        for i in range(len(self.tags)):
            s = self.tags[i].split(',')
            if 'face' in s:
                self.head_support[i] = 1
            if 'torso' in s:
                self.torso_support[i] = 1

        N = len(self.data)
        Nf = self.np_frames.shape[0]

        np_self_keypoints = np.zeros([Nf*2,N,3], dtype=np.float32)
        for i in range(len(self.data)):
            k = self.data[i]
            name = k[0]
            j = 2 if isinstance(k[1], list) else 1
            while j+3<=len(k):
                #weight = ...
                np_self_keypoints[k[j], i, :2] = (k[j+1],k[j+2])
                j += 3

        self.np_self_keypoints = np_self_keypoints

        self.head_rotation_estimates = [None]*Nf
        self.torso_rotation_estimates = [None]*Nf

        self.gen_pixel_table()
        print("Loaded file with", len(self.files), "entries")

    def gen_observation_data(self):
        self.observation_data = {}

        for i in range(len(self.data)):
            k = self.data[i]
            name = k[0]
            j = 2 if isinstance(k[1], list) else 1
            while j+3<=len(k):
                self.observation_data[(name,k[j])] = (k[j+1],k[j+2])
                j += 3

    def gen_pixel_table(self):
        # Generated on load and not updated when new keypoints are added. For solver use.
        Nf = self.np_frames.shape[0]
        self.pixel_table = []

        for name, i in self.observation_data:
            if name in ignored_kps:
                continue
            category = 0
            if name in torso_kps:
                category = 1
            elif name in other_kps:
                category = 2
            if 'w0' in self.flags[name]:
                weight = 0.0
            else:
                weight = self.get_weight(name, i)
            obs = self.observation_data[(name,i)]
            self.pixel_table.append((i%Nf, i>=Nf, self.keypoint_names.index(name), obs[0], obs[1], weight, category))
            """
            pixels = []
            camera_ids = [obs[j] for j in range(0, len(obs), 3)]
            cameras = []
            desc = []
            for k,j in enumerate(camera_ids):
                if frame_weights[j%Nf]==0:
                    continue
                #if j>=Nf:
                #    continue
                output.append((j%Nf, j>=Nf, x, obs[k*3+1:k*3+3]))
            """

    def add_image(self, name):
        # Shift mirrored observations up by one frame
        Nf = self.np_frames.shape[0]
        for x in range(len(self.data)):
            j = 2 if isinstance(self.data[x][1], list) else 1
            for y in range(j, len(self.data[x]), 3):
                if self.data[x][y] >= Nf:
                    self.data[x][y] += 1

        img=PIL.Image.open(name)
        exif = {
            PIL.ExifTags.TAGS[k]: v
            for k, v in img._getexif().items()
            if k in PIL.ExifTags.TAGS
        }

        self.files.append([name, img.width, img.height, 2.0])
        if "FocalLength" in exif:
            self.files[-1][-1] = exif["FocalLength"] / 18.0

        self.np_frames = np.array([x[1:4] for x in self.files])
        self.induced_rotations.append(0)
        if len(self.np_rows) > 0:
            self.np_rows.append(-1)


    def save(self, update_keypoints = True):
        np_rows = self.np_rows
        if len(self.np_rows) == 0:
            data_save = self.data
        else:
            data = self.data
            data_save = []
            #global np_keypoints
            #self.np_keypoints = np.load("found_faces_keypoints_v2.npy")
            #self.np_char_infos = np.load("found_faces_char_infos_v2.npy")
            assert self.np_keypoints.shape[1] == len(self.dump_schema_keypoints_v2)

            for k in range(len(self.data)):
                name = self.data[k][0]
                if not (name in self.dump_schema_keypoints_v2):
                    data_save.append(self.data[k])
                    continue
                m = 2 if isinstance(self.data[k][1], list) else 1
                v = self.data[k][:m]
                col = self.dump_schema_keypoints_v2.index(name)
                #self.np_keypoints[np_rows,col,2]=0.0
                added = False
                while m<len(self.data[k]):
                    frame = data[k][m]
                    if frame >= len(self.files):
                        m += 3
                        continue
                    x,y = data[k][m+1:m+3]
                    x, y = rot90(x, y, self.sensor[0], self.sensor[1], (4-self.induced_rotations[frame])%4, 1)
                    if np_rows[frame]<0:
                        if added:
                            data_save[-1].extend([frame, x, y])
                        else:
                            data_save.append([name, frame, x, y])
                            added = True
                    else:
                        self.np_keypoints[np_rows[frame],col,0] = x
                        self.np_keypoints[np_rows[frame],col,1] = y
                    #wt = 1.0
                    #if name in self.weights:
                    #    if len(self.weights[name]) > frame:
                    #        wt = [1.0, 0.3, 0.1][self.weights[name][frame]]
                    #while len(weights[data[kp_index][0]])<=active_images[side]:
                    #    weights[data[kp_index][0]].append(0)
                    #weights[data[kp_index][0]][active_images[side]] = ord('3')-c
                    #np_keypoints[np_rows[frame],col,2] = wt
                    m += 3

                    #if np_rows[frame] >= 0:
                    #data[k][m] = int(round(data[k][m], 0))

        for k in range(len(data_save)):
            for m in range(len(data_save[k])):
                if isinstance(data_save[k][m], list):
                    continue
                if isinstance(data_save[k][m], str):
                    continue
                data_save[k][m] = int(round(data_save[k][m], 0))

        data_save = [x for x in data_save if len(x)>=4]
#        for k in contours:
#            for m in range(len(contours[k])):
#                for n in range(2):
#                    if isinstance(contours[k][m][n], float):
#                        contours[k][m][n] = int(round(contours[k][m][n], 0))

        for k in range(len(self.files)):
            rot = self.induced_rotations[k]
            if rot & 1:
                self.files[k][1], self.files[k][2] = self.files[k][2], self.files[k][1]

        cfg = self.cfg
        cfg['data'] = data_save
        #cfg['contours']=contours
        cfg['vectors']=self.vectors
        cfg['boxes']=self.boxes
        cfg['tags']=self.tags
        cfg['weights']=self.weights
        #print(cfg)
        s=json.dumps(cfg, indent=4)

        for k in range(len(self.files)):
            rot = self.induced_rotations[k]
            if rot & 1:
                self.files[k][1], self.files[k][2] = self.files[k][2], self.files[k][1]

        if "\"predictions\"" in s:
            files_start = s.find("\"predictions\"")+15
            n = files_start
            files_stop = s.find("}", n)
            part1 = s[:files_start]
            part2 = s[files_start:files_stop]
            part3 = s[files_stop:]
            part2 = part2.replace("\n","")
            while True:
                l = len(part2)
                part2 = part2.replace("  ", " ")
                if len(part2)==l:
                    break
            part2 = part2.replace("] ],", "] ],\n")
            s = part1+"\n"+part2+"\n"+part3

        if "\"contours\"" in s:
            files_start = s.find("\"contours\"")+12
            n = files_start
            files_stop = s.find("}", n)

            part1 = s[:files_start]
            part2 = s[files_start:files_stop]
            part3 = s[files_stop:]
            part2 = part2.replace("\n","")
            while True:
                l = len(part2)
                part2 = part2.replace("  ", " ")
                if len(part2)==l:
                    break
            part2 = part2.replace("] ],", "] ],\n")
            s = part1+"\n"+part2+"\n"+part3

        files_start = s.find("\"files\"")+10
        n = files_start
        bracket_count = 0
        while n<len(s):
            if s[n]=='[':
                bracket_count+=1
            if s[n]==']':
                bracket_count-=1
            if bracket_count<0:
                break
            n+=1
        files_stop = n-1

        part1 = s[:files_start]
        part2 = s[files_start:files_stop]
        part3 = s[files_stop:]
        part2 = part2.replace("\n","")
        while True:
            l = len(part2)
            part2 = part2.replace("  ", " ")
            if len(part2)==l:
                break
        part2 = part2.replace("],", "],\n")
        s = part1+"\n"+part2+"\n"+part3
        f=open(self.fn, "w")
        f.write(s)
        f.close()
        if update_keypoints and len(np_rows) > 0:
            np.save("found_faces_keypoints_v2.npy", self.np_keypoints)
