import cv2 as cv
import numpy as np
import torch
import math
import copy
import os
try:
    import triton
    import triton.language as tl
except:
    pass
from torch import nn
import psutil

from alphapose.models import builder
from alphapose.utils.config import update_config
from alphapose.utils.transforms import get_func_heatmap_to_coord, heatmap_to_coord_simple, heatmap_to_coord_simple_regress
from alphapose.utils.detector import DetectionLoader
from alphapose.utils.presets import SimpleTransform, SimpleTransform3DSMPL

from alphapose.utils.bbox import (_box_to_center_scale, _center_scale_to_box,
                    _clip_aspect_ratio)
from alphapose.utils.transforms import (addDPG, affine_transform, flip_joints_3d,
                          get_affine_transform, im_to_torch)


import argparse

from detector.yolo_api import YOLODetector
from detector.yolo_cfg import cfg

from typing import Optional
import time


alphapose_ids={
0: "nose_tip_rough",
1: "eye_l",
2: "eye_r",
3: "ear_l",
4: "ear_r",
5: "shoulder_l",
6: "shoulder_r",
7: "elbow_l",
8: "elbow_r",
9: "wrist_l",
10: "wrist_r",
11: "hip_l",
12: "hip_r",
13: "knee_l",
14: "knee_r",
15: "ankle_l",
16: "ankle_r",
18: "chest_top",
34: "menton",
45: "brow_r",
50: "brow_l",
48: "brow_inner_l",
47: "brow_inner_r",
(47,48): "brow_center",
52: "brow_outer_l",
43: "brow_outer_r",
53: "nose_bridge",
56: "nose_tip",
59: "nose_low",
62: "eye_outer_r",
(63,64): "eye_top_r",
65: "eye_inner_r",
(66,67): "eye_bot_r",
68: "eye_inner_l",
(69,70): "eye_top_l",
71: "eye_outer_l",
(72,73): "eye_bot_l",
74: "lip_r",
77: "lip_top",
80: "lip_l",
83: "lip_bot",
88: "lip_top_inner",
92: "lip_bot_inner",
}

face_keypoint_names = [
"nose_tip_rough",
"nose_tip",
"eye_l",
"eye_r",
"ear_l",
"ear_r",
"menton",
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
"eye_outer_r",
"eye_top_r",
"eye_inner_r",
"eye_bot_r",
"eye_inner_l",
"eye_top_l",
"eye_outer_l",
"eye_bot_l",
"lip_r",
"lip_top",
"lip_l",
"lip_bot",
"lip_top_inner",
"lip_bot_inner"
]


alphapose_links_head_core=[
("nose_tip","eye_l"),
("nose_tip","eye_r"),
("eye_l","ear_l"),
("eye_r","ear_r")
]

alphapose_links_head=[
("nose_tip","nose_bridge"),
("nose_bridge","eye_inner_l"),
("eye_inner_l","eye_outer_l"),
("nose_bridge","eye_inner_r"),
("eye_inner_r","eye_outer_r"),
("lip_l","lip_top"),
("lip_r","lip_top"),
("lip_l","lip_bot"),
("lip_r","lip_bot"),
("lip_bot","menton")
]

alphapose_links_torso=[
("shoulder_l","chest_top"),
("shoulder_r","chest_top"),
("shoulder_l","elbow_l"),
("shoulder_r","elbow_r"),
("elbow_l","wrist_l"),
("elbow_r","wrist_r"),
("chest_top","hip_l"),
("chest_top","hip_r"),
("hip_l","knee_l"),
("hip_r","knee_r"),
("knee_l","ankle_l"),
("knee_r","ankle_r")
]



alphapose_head_ids=[
# face principals
0,1,2,3,4,
#head top
17,

# face contour
26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,
# right brow
43,44,45,46,47,
# left brow
48,49,50,51,52,
# nose contour (profile)
53, 54, 55, 56, 
# below the nose
57, 58, 59, 60, 61,
# right eye
62, 63, 64, 65, 66, 67,
# lip contour, outer (clockwise starting from lip_r)
74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
# lip contour, inner (clockwise starting from just inside lip_r)
86, 87, 88, 89, 90, 91, 92, 93
# these are followed by hand (and foot?) keypoints
]

# Other keypoints:
# 19 is hip_center (roughly between 11 and 12 but higher)
# 20 is left big toe
# 21 is right big toe
# 22 is left small toe
# 23 is right small toe
# 24 is left heel
# 25 is right heel

class Box:
    left: float
    right: float
    top: float
    bottom: float

    def __init__(self, left, top, right, bottom):
        self.left = left
        self.right = right
        self.top = top
        self.bottom = bottom

    def __repr__(self):
        return "Box(%.3f ... %.3f, %.3f ... %.3f)" % (self.left, self.right, self.top, self.bottom)

    def to_int(self):
        self.left=int(self.left)
        self.right=int(self.right)
        self.top=int(self.top)
        self.bottom=int(self.bottom)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

def bounding_box(v):
    return Box(left=min([x[0] for x in v]), right=max([x[0] for x in v]), top=min([x[1] for x in v]), bottom=max([x[1] for x in v]))

scale_factor = 0.25
def draw_bounding_box(im, box, color=(0,0,0), w=None):
    if not isinstance(box, Box):
        print("WARNING: draw_bounding_box with old-style box")
        box = Box(left=box[0], top=box[1], right=box[2], bottom=box[3])
    box = copy.deepcopy(box)
    box.to_int()

    #box = list([int(x) for x in box])
    dual_color=(255-color[0],255-color[1],255-color[2])
    if w is None:
        w = max(1, int(2./scale_factor))
    cv.line(im, (box.left, box.top), (box.left, box.bottom), color, w)
    cv.line(im, (box.right, box.bottom), (box.left, box.bottom), color, w)
    cv.line(im, (box.right, box.bottom), (box.right, box.top), color, w)
    cv.line(im, (box.left, box.top), (box.right, box.top), color, w)

    cv.line(im, (box.left+w, box.top+w), (box.left+w, box.bottom-w), dual_color, w)
    cv.line(im, (box.right-w, box.bottom-w), (box.left+w, box.bottom-w), dual_color, w)
    cv.line(im, (box.right-w, box.bottom-w), (box.right-w, box.top+w), dual_color, w)
    cv.line(im, (box.left+w, box.top+w), (box.right-w, box.top+w), dual_color, w)


def mean_deviation(v, vmean, weight):
    vf = v.astype(np.float32)
    vmeanf = vmean.astype(np.float32)
    return np.sum(np.abs(vf-vmeanf)*weight) / (v.shape[0]*v.shape[1])

def variance(v, weight):
    return np.sum(np.abs(v)*weight) / (v.shape[0]*v.shape[1])

def get_sharpness(im, d):
    #d = max(2, int(im.shape[0]/50.), int(im.shape[1]/50.))
    if im.shape[0]<50. or im.shape[1]<50.:
        return 0, 0

    if im.shape[0]>128. or im.shape[1]>128.:
        downscale_ratio = min(128./im.shape[0], 128./im.shape[1])
        im = cv.resize(im, (int(im.shape[1]*downscale_ratio), int(im.shape[0]*downscale_ratio)))

    sobelx = cv.Sobel(im, cv.CV_64F, 1, 0, ksize=3)  # Horizontal edges
    sobely = cv.Sobel(im, cv.CV_64F, 0, 1, ksize=3)  # Vertical edges
     
    # Compute gradient magnitude
    weight = cv.magnitude(sobelx, sobely)
    weight = cv.blur(weight, (3, 3), 0.0)
    #print(weight[0,0:5])

    #weight2 = cv.Laplacian(im, cv.CV_64F, ksize=3)
    #print(weight2[0, 0:5])
    #print(gradient_magnitude)
    #gradient_magnitude = cv.convertScaleAbs(gradient_magnitude)
    
    d1 = int(math.floor(d*2+0.5))
    if d1 < 3:
        d1 = 3
    if not (d1 & 1):
        d1 += 1

    blur_d1 = cv.blur(im, (d1, d1), 0.0)
    blur_d2 = cv.blur(blur_d1, (d1, d1), 0.0)
    blur_d3 = cv.blur(blur_d2, (d1, d1), 0.0)
    blur_d4 = cv.blur(blur_d3, (d1, d1), 0.0)

    mean_color = np.sum(im.astype(np.float32), axis=(0,1)) / (im.shape[0]*im.shape[1])
    strength = mean_deviation(im, mean_color[None,None,:], weight)
    old_strength = mean_deviation(im, blur_d3, weight)
    #print("Strength:", strength, old_strength)

    sharpness = mean_deviation(im, blur_d1, weight) / strength
    #print(mean_deviation(im, blur_d1, weight))
    #print(mean_deviation(im, blur_d2, weight))
    #print(mean_deviation(im, blur_d3, weight))
    #print(mean_deviation(blur_d3, blur_d4, weight))
    #print(strength)

    # Display result
    # cv.imshow("Aligner", gradient_magnitude)
    #cv.waitKey(-1)
    #cv.imshow("Aligner", blur_d3)
    #cv.waitKey(-1)

    im = im.astype(np.float32)

    """
    stdev = variance(im)
    delta_x  = im[:, :-2*d] - 2*im[:, d:-d] + im[:, 2*d:]
    delta_y  = im[:-2*d, :] - 2*im[d:-d, :] + im[2*d:, :]

    delta_xy  = im[:-2*d, :-2*d] - 2*im[d:-d, d:-d] + im[2*d:, 2*d:]
    delta_xy2  = im[2*d:, :-2*d] - 2*im[d:-d, d:-d] + im[:-2*d, 2*d:]
    #print(variance(delta_x), variance(delta_y), variance(delta_xy), variance(delta_xy2), stdev)
    sh1 = max(variance(delta_x), variance(delta_y), variance(delta_xy), variance(delta_xy2)) / stdev
    """
    sh2 = 1000
    cprev=1000
    sprev=1000
    for phi in range(0, int(3.14*d)):
        c = int(d*math.cos(float(phi)/d))
        s = int(d*math.sin(float(phi)/d))
        #c2 = int(math.floor(c/2.+0.5))
        #s2 = int(math.floor(s/2.+0.5))
        if c==cprev and s==sprev:
            continue
        sa = abs(s)
        ca = abs(c)
        if c==0:
            delta = im[:, :-2*sa] - 2*im[:, sa:-sa] + im[:, 2*sa:]
        elif s==0:
            delta = im[:-2*ca, :] - 2*im[ca:-ca, :] + im[2*ca:, :]
        elif c>0 and s>0:
            delta = im[:-2*c, :-2*s] - 2*im[c:-c, s:-s] + im[2*c:, 2*s:]
        elif c<0 and s>0:
            delta = im[-2*c:, :-2*s] - 2*im[-c:c, s:-s] + im[:2*c, 2*s:]
        elif c>0 and s<0:
            delta = im[:-2*c, -2*s:] - 2*im[c:-c, -s:s] + im[2*c:, :2*s]
        else:
            delta = im[-2*c:, -2*s:] - 2*im[-c:c, -s:s] + im[:2*c, :2*s]
        dy = abs(c)
        dx = abs(s)
        w = weight[dy:dy+delta.shape[0], dx:dx+delta.shape[1]]
        #print(delta[0,0], w[0,0])
        sh = variance(delta, w)
        #print(phi, c, s, ": %.4f" % sh)
        sh2 = min(sh2, sh/strength)
        cprev=c
        sprev=s

    return sharpness, sh2

def corners(v):
    return ((v.left,v.top), (v.right,v.top), (v.left,v.bottom), (v.right,v.bottom))

def estimate_mean_displacement(im1, im2):
    # The camera was turned from im1 to im2. The majority of pixels are identical, but displaced by a fixed amount.
    """
    orb = cv.ORB_create()
    keypoints1, descriptors1 = orb.detectAndCompute(im1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(im2, None)
    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    matches = bf.match(descriptors1, descriptors2)
    matches = sorted(matches, key=lambda x: x.distance)
    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
    print(H)
    """
    im1 = cv.resize(im1, (int(im1.shape[1]*0.25), int(im1.shape[0]*0.25)))
    im2 = cv.resize(im2, (int(im2.shape[1]*0.25), int(im2.shape[0]*0.25)))

    orb = cv.ORB_create()
    keypoints1, descriptors1 = orb.detectAndCompute(im1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(im2, None)
    if descriptors1 is None or descriptors2 is None:
        return None
    try:
        bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
        matches = bf.match(descriptors1, descriptors2)
        matches = sorted(matches, key=lambda x: x.distance)
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        H, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
        if H is None:
            return None
        H[0,2] *= 4
        H[1,2] *= 4
        H[2,0] *= 0.25
        H[2,1] *= 0.25
        #print(H)
        return H
    except:
        print("Homography estimator threw an exception, returning None")
        return None

    """
    im1g = cv.cvtColor(im1, cv.COLOR_RGB2GRAY)
    im2g = cv.cvtColor(im2, cv.COLOR_RGB2GRAY)
    flow = cv.calcOpticalFlowFarneback(
        im1g, im2g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    print(flow, len(flow), im1.shape)
    """

@triton.jit
def warp_affine_transform_kernel(dst, src, w, h, dst_w, dst_h,
    m11: float, m12: float, m13: float, m21: float, m22: float, m23: float,
    flip_rgb: tl.constexpr,
    bilinear: tl.constexpr,
    alpha: tl.constexpr,
    extend: tl.constexpr = False):
    x = (tl.program_id(0)*64 + tl.arange(0,64)).cast(tl.int32)
    y = tl.program_id(1).cast(tl.int32)

    #src_x = (m11*x + m12*y + m13 + 0.5)
    #src_y = (m21*x + m22*y + m23 + 0.5)

    if bilinear:
        src_x = (m11*x + m12*y + m13)
        src_y = (m21*x + m22*y + m23)
    else:
        src_x = (m11*x + m12*y + m13 + 0.5)
        src_y = (m21*x + m22*y + m23 + 0.5)

    src_ix = src_x.cast(tl.int32)
    src_iy = src_y.cast(tl.int32)
    fx = src_x - src_ix
    fy = src_y - src_iy

    if extend:
        src_ix = tl.maximum(src_ix, 0)
        src_iy = tl.maximum(src_iy, 0)
        src_ix = tl.minimum(src_ix, w-1)
        src_iy = tl.minimum(src_iy, h-1)
        load_mask = True
        load_mask_01 = True
        load_mask_10 = True
        load_mask_11 = True
    else:
        inbounds_x = (src_ix>=0) and (src_ix<w)
        inbounds_y = (src_iy>=0) and (src_iy<h)
        inbounds_x1 = (src_ix+1>=0) and (src_ix+1<w)
        inbounds_y1 = (src_iy+1>=0) and (src_iy+1<h)
        load_mask = inbounds_x and inbounds_y
        load_mask_01 = inbounds_x1 and inbounds_y
        load_mask_10 = inbounds_x and inbounds_y1
        load_mask_11 = inbounds_x1 and inbounds_y1

    for it in range(3):
        v_src_00 = tl.load(src + src_ix*3 + src_iy*3*w + it, mask = load_mask, other=0)

        if bilinear:
            v_src_01 = tl.load(src + tl.minimum(src_ix+1, w-1)*3 + src_iy*3*w + it, mask = load_mask_01, other=0)
            v_src_10 = tl.load(src + src_ix*3 + tl.minimum(src_iy+1, h-1)*3*w + it, mask = load_mask_10, other=0)
            v_src_11 = tl.load(src + tl.minimum(src_ix+1, w-1)*3 + tl.minimum(src_iy+1,h-1)*3*w + it, mask = load_mask_11, other=0)

            v_src = v_src_00*(1-fx)*(1-fy) + v_src_01*fx*(1-fy) + v_src_10*(1-fx)*fy + v_src_11*fx*fy
        else:
            v_src = v_src_00

        if flip_rgb:
            store_it = 2-it
        else:
            store_it = it
        if not alpha:
            tl.store(dst + x*3 + y*3*dst_w + store_it, v_src, mask=(x<dst_w and y<dst_h))
        else:
            tl.store(dst + x*4 + y*4*dst_w + store_it, v_src, mask=(x<dst_w and y<dst_h))

    if alpha:
        tl.store(dst + x*4 + y*4*dst_w + 3, load_mask*255, mask=(x<dst_w and y<dst_h))

    #v_src = tl.load(src + src_ix*3 + src_iy*3*w + 1, mask = load_mask, other=64)
    #tl.store(dst + x*3 + y*3*dst_w + 1, v_src, mask=(x<w and y<h))

    #v_src = tl.load(src + src_ix*3 + src_iy*3*w + 2, mask = load_mask, other=192)
    #tl.store(dst + x*3 + y*3*dst_w + 2, v_src, mask=(x<w and y<h))


def gpu_warp_affine(gpu_src, trans, new_size, bilinear, alpha):
    inp_w, inp_h = new_size
    img = torch.zeros((inp_h, inp_w, 4 if alpha else 3), dtype=torch.uint8, device=gpu_src.device)
    #torch.cuda.synchronize()
    #print(gpu_src.shape[1], gpu_src.shape[0], inp_w, inp_h)
    warp_affine_transform_kernel[triton.cdiv(inp_w, 64), inp_h](img, gpu_src, 
        gpu_src.shape[1], gpu_src.shape[0],
        inp_w, inp_h,
        trans[0][0], trans[0][1], trans[0][2],
        trans[1][0], trans[1][1], trans[1][2],
        flip_rgb=False,
        bilinear=bilinear,
        alpha=alpha)
    return img.cpu().numpy()

def gpu_transform(dst, field, gpu_src, bbox, flip_rgb=True, extend=False):
    _input_size = (256, 192)
    _aspect_ratio = float(_input_size[1]) / _input_size[0]
    xmin, ymin, xmax, ymax = bbox.left, bbox.top, bbox.right, bbox.bottom
    center, scale = _box_to_center_scale(
        xmin, ymin, xmax - xmin, ymax - ymin, _aspect_ratio)
    #scale = scale * 1.0

    inp_h, inp_w = _input_size

    trans = get_affine_transform(center, scale, 0, [inp_w, inp_h])

    img = torch.zeros((inp_h, inp_w, 3), dtype=torch.uint8, device=gpu_src.device)
    #torch.cuda.synchronize()
    warp_affine_transform_kernel[triton.cdiv(inp_w, 64), inp_h](img, gpu_src, 
        gpu_src.shape[1], gpu_src.shape[0],
        inp_w, inp_h,
        1./trans[0][0], 0.0, -trans[0][2]/trans[0][0], 0.0, 1./trans[1][1], -trans[1][2]/trans[1][1],
        flip_rgb=flip_rgb,
        bilinear=True,
        alpha=False,
        extend=extend,
        num_warps=1)
    img = img.to(torch.float32).permute(2,0,1)/256.
    #torch.cuda.synchronize()

    bbox = _center_scale_to_box(center, scale)

    img[0].add_(-0.406)
    img[1].add_(-0.457)
    img[2].add_(-0.480)

    dst[field] = img

    return dst, Box(left=bbox[0], top=bbox[1], right=bbox[2], bottom=bbox[3])


# Generalized version.
# Given an image gpu_src, a center location, tilt angle, width and height, do the following:
# - Extend width and height to proper aspect ratio
# - Collect a 192x256 image centered at 'center', rotated by tilt degrees
def gpu_transform_general(dst, field, gpu_src, center, tilt, w, h):
    _input_size = (256, 192)
    _aspect_ratio = 192. / 256. #float(_input_size[1]) / _input_size[0]
    #xmin, ymin, xmax, ymax = bbox.left, bbox.top, bbox.right, bbox.bottom
    #center, scale = _box_to_center_scale(
    #    xmin, ymin, xmax - xmin, ymax - ymin, _aspect_ratio)

    if w < h * _aspect_ratio:
        w = int(h*_aspect_ratio)
    else:
        h = int(w/_aspect_ratio)
    scale = w / _input_size[1]

    cs = math.cos(tilt)
    ss = math.sin(tilt)

    #  out[x,y] = in[m11*x + m12*y + m13, m21*x + m22*y + m23]
    # 
    # I want: out[96,128] = in[center.x, center.y]
    # 
    # center.x = m11*96 + m12*128 + m13
    # center.y = m21*96 + m22*128 + m23
    H = [
        [scale*cs, -scale*ss, center[0] - scale*(cs*(_input_size[1]/2) - ss*(_input_size[0]/2))],
        [scale*ss, scale*cs, center[1] - scale*(ss*(_input_size[1]/2) + cs*(_input_size[0]/2))]
    ]


    full_size = (w, h)
    Hfull = [
        [cs, -ss, center[0] - (cs*w/2 - ss*h/2)],
        [ss, cs, center[1] - (ss*w/2 + cs*h/2)]
    ]

    inp_h, inp_w = _input_size
    #trans = get_affine_transform(center, scale, 0, [inp_w, inp_h])

    img = torch.zeros((inp_h, inp_w, 3), dtype=torch.uint8, device=gpu_src.device)
    #torch.cuda.synchronize()
    warp_affine_transform_kernel[triton.cdiv(inp_w, 64), inp_h](img, gpu_src, 
        gpu_src.shape[1], gpu_src.shape[0],
        inp_w, inp_h,
        H[0][0], H[0][1], H[0][2],
        H[1][0], H[1][1], H[1][2],
        flip_rgb=True,
        bilinear=True,
        alpha=False,
        extend=True,
        num_warps=1)
    img = img.to(torch.float32).permute(2,0,1)/256.
    #torch.cuda.synchronize()

    #bbox = _center_scale_to_box(center, scale)

    img[0].add_(-0.406)
    img[1].add_(-0.457)
    img[2].add_(-0.480)

    dst[field] = img

    return dst, H, full_size, scale, Hfull


def cos_angle(v1, v2):
    return (v1[0]*v2[0]+v1[1]*v2[1])/(np.linalg.norm(v1)*np.linalg.norm(v2))

def angle(v1, v2): # directed (clockwise)
    v1_ = v1 / np.linalg.norm(v1)
    v2_ = v2 / np.linalg.norm(v2)

    #v1t = np.array([-v1_[1], v1_[0]])
    phi = math.asin(max(-1,min(1,-v1_[1]*v2_[0]+v1_[0]*v2_[1])))
    if cos_angle(v1_, v2_) >= 0.0:
        return phi
    elif phi >= 0.0:
        return math.pi - phi
    else:
        return -math.pi + phi

def vector(p1, p2):
    return np.array([p1[0]-p2[0], p1[1]-p2[1]])

def distance(p1, p2):
    return max(0.0001, math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2))


def get_face(im, c, annotate, size=512, tilt=0, alpha=False, color_shift = None, stretch = False, scale_mult = 1.0, get_transform = False, offset = (0, 0), from_full_frame = False, perspective_correct = False, focal_length = 36.0):
    if c.face_size < 1:
        if get_transform:
            return im, None, None
        return im, None

    kps = c.keypoints if from_full_frame else c.view_keypoints 

    #print("tilt", c.face_tilt, "turn", c.face_turn)
    face_keypoints = [kps[alphapose_ids[x]] for x in alphapose_head_ids if (x in alphapose_ids) and (alphapose_ids[x] in kps)]

    if ('nose_tip' in c.keypoints) and ('eye_outer_l' in c.keypoints) and ('eye_outer_r' in c.keypoints) and (c.face_size > 16.):
        center = kps['nose_tip']
        el = kps['eye_outer_l']
        er = kps['eye_outer_r']
        ve = vector(el, er).astype(np.float32)
        tve = np.array([-ve[1],ve[0]])
        #print(ve)
        #tilt = math.atan2(ve[1], ve[0])
        center2 = np.array([(el[0]+er[0])/2., (el[1]+er[1])/2.])
        lve  = np.linalg.norm(ve)
        if lve > 0.0001:
            #ve /= lve
            #t = (center[0]-er[0])*ve[0] + (center[1]-er[1])*ve[1]
            #t /= lve
            #print(t)
            #face_center = center2 + 0.5*ve*lve*(1.-t) + tve*(c.face_size/lve)
            #print(center2, ve*lve, c.face_turn)
            #print("Face center corrections: horizontal: %.3f, vertical: %.3f" % (0.8*c.face_size*c.face_turn, )
            if annotate:
                print("Center mode 1")
            face_center = center2 + 0.8*(ve/lve)*c.face_size*c.face_turn + 0.8*c.face_tilt*tve*(c.face_size/lve)
        else:
            box = bounding_box(face_keypoints)
            #print("eye l/r merged")
            #print("Center mode 1a")
            face_center = (box.left+box.right)/2., (box.top+box.bottom)/2.
        #dim = ch.face_size * 3.0 
    elif ('skull_back' in c.keypoints) and ('nose_tip' in c.keypoints):
        if annotate:
            print("Center mode 2")
        face_center = np.array(kps['nose_tip'])*0.5 + np.array(kps['skull_back'])*0.5
    elif ('nose_bridge' in c.keypoints) and ('eye_outer_l' in c.keypoints) and ('ear_l' in c.keypoints):
        if annotate:
            print("Center mode 3")
        face_center = np.array(kps['ear_l'])*0.7 + np.array(kps['nose_bridge'])*0.3
        if 'menton' in c.keypoints:
            face_center = face_center*1.3 + np.array(kps['menton'])*-0.3
    elif ('nose_bridge' in c.keypoints) and ('eye_r' in c.keypoints) and ('eye_outer_r' in c.keypoints):
        if annotate:
            print("Center mode 3")
        face_center = np.array(kps['ear_r'])*0.7 + np.array(kps['nose_bridge'])*0.3
        if 'menton' in c.keypoints:
            face_center = face_center*1.3 + np.array(kps['menton'])*-0.3
    elif ('skull_base' in c.keypoints) and ('skull_top' in c.keypoints):
        if annotate:
            print("Center mode 4")
        face_center = np.array(kps['skull_base'])*0.5 + np.array(kps['skull_top'])*0.5
        if 'eye_outer_l' in c.keypoints:
            face_center = face_center*0.6 + np.array(kps['eye_outer_l'])*0.4
        elif 'eye_outer_r' in c.keypoints:
            face_center = face_center*0.6 + np.array(kps['eye_outer_r'])*0.4
    else:
        if annotate:
            print("Center mode 5")
        box = bounding_box(face_keypoints)
        face_center = (box.left+box.right)/2., (box.top+box.bottom)/2.
        """
        if padded_face_box[0]<0:
            dx = -padded_face_box[0]
            padded_face_box[0] += dx
            padded_face_box[2] += dx
        if padded_face_box[1]<0:
            dy = -padded_face_box[1]
            padded_face_box[1] += dy
            padded_face_box[3] += dy
        if padded_face_box[2]>im.shape[1]:
            dx = padded_face_box[2] - im.shape[1]
            padded_face_box[0] -= dx
            padded_face_box[2] -= dx
        if padded_face_box[3]>im.shape[0]:
            dy = padded_face_box[3] - im.shape[0]
            padded_face_box[1] -= dy
            padded_face_box[3] -= dy
        """
    face_center = (face_center[0] + offset[0], face_center[1] + offset[1])
    padded_face_box = [int(face_center[0]-c.face_size*2), 
                      int(face_center[1]-c.face_size*2), 
                      int(face_center[0]+c.face_size*2), 
                      int(face_center[1]+c.face_size*2)]

    view = np.copy(im, order="C")
    #print(padded_face_box)
    if annotate:
        c.draw(view, scale=2 if padded_face_box[3]-padded_face_box[1]>128 else 1)

    #print(c.view_keypoints)
    face_kps = [kps[x] for x in face_keypoint_names if x in kps]

    #if tilt==0:
    #    face = view[padded_face_box[1]:padded_face_box[3], padded_face_box[0]:padded_face_box[2]]
    #    return cv.resize(face, (size,size))

    w = padded_face_box[2] - padded_face_box[0]
    h = padded_face_box[3] - padded_face_box[1]
    padded_mid_x = padded_face_box[0]+w/2
    padded_mid_y = padded_face_box[1]+h/2
    scale = (w/size)*scale_mult
    cs = math.cos(tilt)
    ss = math.sin(tilt)
    m13 = padded_mid_x - scale*(cs*(size/2) - ss*(size/2))
    m23 = padded_mid_y - scale*(ss*(size/2) + cs*(size/2))


    # gpu_warp_affine does:
    #  out[x,y] = in[m11*x + m12*y + m13, m21*x + m22*y + m23]

    # I want:
    # out[size/2, size/2] = in[padded_mid_x, padded_mid_y]

    # padded_mid_x = cs*(s/2) - ss*(s/2) + m13
    # padded_mid_y = ss*(s/2) + cs*(s/2) + m23
    H = [[scale*cs,-scale*ss,m13],[scale*ss,scale*cs,m23]]

    dev = torch.device("cuda:0")
    #print(im.shape)
    gpu_im = torch.from_numpy(view).to(dev)

    if perspective_correct:
        assert from_full_frame
        # This is tricky. The frame is a frame in standard orthogonal projection. It means that there are distortions toward the corners. We need to correct for them,
        # returning an image as it would be if the camera were pointed straight at the center of the face.

        # We start with the ray (x0, y0, 1) and rotate it by (small) phi and theta around axes x and y.
        #
        # (x0, y0, 1) -> (x0, y0 cos phi + sin phi, -y0 sin phi + cos phi) -> (x0 cos theta + (-y0 sin phi + cos phi) sin theta, y0 cos phi + sin phi, - x0 sin theta + (-y0 sin phi + cos phi) cos theta)
        # ~ (x0 - y0 phi theta + theta, y0 + phi, - x0 theta - y0 phi + 1)
        # x0' ~ (x0 - y0 phi theta + theta) / (1 - x0 theta - y0 phi) ~ (x0 - y0 phi theta + theta) * (1 + x0 theta + y0 phi)
        # y0' ~ (y0 + phi) / (1 - x0 theta - y0 phi) ~ (y0 + phi) * (1 + x0 theta + y0 phi)
        #
        # x0' ~ x0 - y0 phi theta + theta + (x0 - y0 phi theta + theta) (x0 theta + y0 phi) 
        # = x0 - y0 phi theta + theta + (x0  x0 theta - y0 phi theta  x0 theta + theta  x0 theta) + (x0 y0 phi - y0 phi theta y0 phi + theta y0 phi) 
        # to 1st power in angles, 
        # x0' ~ x0 + theta + x0^2 theta + x0 y0 phi 
        # y0' ~ y0 + phi  +  x0 y0 theta + y0^2 phi

        # So, the transform is:
        # dx' = dx (1+x0^2) + dy (x0 y0)
        # dy' = dx (x0 y0) + dy (1+y0^2)

        # meaning, to compute the pixel at (dx, dy), we fetch the location (center_x+dx', center_y+dy') of the framebuffer

        # Where
        image_width = im.shape[1]
        image_height = im.shape[0]
        x0 = (face_center[0]-image_width/2) / ((focal_length/18.) * image_width)
        y0 = (face_center[1]-image_height/2) / ((focal_length/18.) * image_width)

        xx = 1 + x0*x0
        xy = x0*y0
        yy = 1 + y0*y0
        # possibly up to a sign and a multiple of 2 somewhere

        #  out[x,y] = in[m11*(x*xx + y*xy) + m12*(x*xy + y*yy) + m13, m21*(x*xx+y*xy) + m22*(x*xy+y*yy) + m23]
        # = in [ (m1*xx + m12*xy)*x + (m11*xy + m12*yy)*y + m13, (m21*xx + m22*xy)*x + (m21*xy + m22*yy)*y + m23]

        H = [[H[0][0]*xx + H[0][1]*xy, H[0][0]*xy + H[0][1]*yy, H[0][2]],
              [H[1][0]*xx + H[1][1]*xy, H[1][0]*xy + H[1][1]*yy, H[1][2]]]

        face = gpu_warp_affine(gpu_im, H, (size, size), bilinear=True, alpha=alpha)
    else:
        face = gpu_warp_affine(gpu_im, H, (size, size), bilinear=True, alpha=alpha)

    # The next tricky part is to correctly apply this to alpha_layer calculation and to the transformation we're returning.

    alpha_layer = np.zeros((face.shape[0], face.shape[1], 1), dtype=np.float32)

    det = H[0][0]*H[1][1]-H[0][1]*H[1][0]
    inv_trans = [[H[1][1]/det, H[1][0]/det, H[0][2]],
        [H[0][1]/det, H[0][0]/det, H[1][2]]]
    inv_trans[0][2] = -inv_trans[0][0]*H[0][2]-inv_trans[0][1]*H[1][2]
    inv_trans[1][2] = -inv_trans[1][0]*H[0][2]-inv_trans[1][1]*H[1][2]

    if alpha:

        xc = torch.arange(face.shape[1])[None,:].to(dev)
        yc = torch.arange(face.shape[0])[:,None].to(dev)

        alpha_layer = torch.from_numpy(alpha_layer).to(dev)

        for kp in face_keypoint_names:
            if not kp in c.keypoints:
                continue

            x, y, _ = kps[kp]
            #if from_full_frame and char.rot != 0:
            #    x, y = rot90(x, y, image.shape[1], image.shape[0], (4-char.rot)%4, mode=0)

            #x1 = inv_trans[0][0]*(x-H[0][2]) + inv_trans[0][1]*(y-H[1][2])
            #y1 = inv_trans[1][0]*(x-H[0][2]) + inv_trans[1][1]*(y-H[1][2])
            x1 = inv_trans[0][0]*x + inv_trans[0][1]*y + inv_trans[0][2]
            y1 = inv_trans[1][0]*x + inv_trans[1][1]*y + inv_trans[1][2]

            #check_x = x1*new_transform[0][0]+y1*new_transform[0][1]+new_transform[0][2]
            #check_y = x1*new_transform[1][0]+y1*new_transform[1][1]+new_transform[1][2]
            #print(kp, x1, y1)
            r = (xc-x1)**2 + (yc-y1)**2
            s = 64. * (128. if ('ear_' in kp) else 64.) * (size/256.) * (size/256.)
            r = torch.exp(-r/s)
            r = torch.minimum(torch.ones([1],dtype=torch.float32).to(dev), 2*r)
            #print(x,y,"=>",x1,y1,"=>",check_x,check_y)
            alpha_layer = torch.maximum(alpha_layer, r[:,:,None])

            # for debug purposes:
            #x = int(x)
            #y = int(y)
            #if x>=0 and y>=0 and x<gpu_im.shape[1] and y<gpu_im.shape[0]:
            #    gpu_im[y,x,:] = (255,0,255)
            #face_kps.append((x,y))
        alpha_layer = alpha_layer.cpu().numpy()

        alpha_layer *= (face[:,:,3:4]>0).astype(np.float32)
        face = face.astype(np.float32)
        face = face*alpha_layer + 128.*(1.-alpha_layer)
        face[:,:,3:4] = alpha_layer*255.
        face = face.astype(np.uint8)
        #cv.imshow("Aligner", face )
        #cv.waitKey(-1)


    face_kps2 = []
    for x, y, _ in face_kps:
        x1 = inv_trans[0][0]*x + inv_trans[0][1]*y + inv_trans[0][2]
        y1 = inv_trans[1][0]*x + inv_trans[1][1]*y + inv_trans[1][2]
        face_kps2.append((x1, y1))
        """
        x_ = x - H[0][2]
        y_ = y - H[1][2]
        x__ = (x_*cs + y_*ss) / scale
        y__ = (-x_*ss + y_*cs) / scale
        face_kps2.append((x__, y__))
        """


    if color_shift is not None:
        face = face.astype(np.float32) * (1./255.)
        face[:,:,:3] += color_shift[None, None, :]
        face = np.clip(face, 0, 1)
        face = (face*255.).astype(np.uint8)

    if stretch:
        face = torch.from_numpy(face).to(dev)
        face = fix_brightness(face)
        face = face.cpu().numpy()

    if get_transform:
        """
        T = [[0,0,0],[0,0,0]]
        T[0][2] = (-H[0][2]*cs - H[1][2]*ss)/scale
        T[1][2] = (H[0][2]*ss - H[1][2]*cs)/scale
        T[0][0] = cs/scale
        T[0][1] = ss/scale
        T[1][0] = -ss/scale
        T[1][1] = cs/scale
        """
        return face, face_kps2, inv_trans

    return face, face_kps2

# nose_tip is twice by accident (this is harmless, and hard to fix since I need to rewrite the dump file)
dump_schema_keypoints=[
    'ankle_l', 'ankle_r', 'brow_center', 'brow_inner_l', 'brow_inner_r', 
    'brow_l', 'brow_outer_l', 'brow_outer_r', 'brow_r', 'chest_top', 
    'ear_l', 'ear_r', 'elbow_l', 'elbow_r', 'eye_bot_l', 
    'eye_bot_r', 'eye_inner_l', 'eye_inner_r', 'eye_l', 'eye_outer_l', 
    'eye_outer_r', 'eye_r', 'eye_top_l', 'eye_top_r', 'hip_l', 
    'hip_r', 'knee_l', 'knee_r', 'lip_bot', 'lip_bot_inner', 
    'lip_l', 'lip_r', 'lip_top', 'lip_top_inner', 'menton', 
    'nose_bridge', 'nose_low', 'nose_tip', 'nose_tip_rough', 'shoulder_l', 
    'shoulder_r', 'wrist_l', 'wrist_r']

#dump_schema_char_info_v1=[
#"id", "frame_num", "rot", "face_size", "face_turn", "face_tilt"
#]

dump_schema_char_info = ["id", "frame_num", "rot", "face_size", "face_turn", "face_tilt"]

class character_view:
    body_box: Box  # (left, right, top, bottom)
    head_box: Box  # (left, right, top, bottom)

    view: Optional[np.ndarray] # cropped and possibly rotated so that the head points straight up; not serialized

    head_leg_ratio: Optional[float] # if known (requires both legs and head to be visible), otherwise -1
    head_torso_ratio: Optional[float] # ditto
    head_body_ratio: Optional[float] # ditto (this is only set if the character is judged to be 'upright', not sitting/crouching, etc. - both legs are straight and parallel to spine)

    keypoints: dict # a dict from named keypoints to (x,y) coordinates in the full image

    view_keypoints: dict # ditto, but within the view
    rot: int # image rotation (0-3 inclusive)
    frame_num: int # frame number in the video stream
    id: int # global identifier (nonnegative), or -1 if not yet assigned

    face_size: float # Overall face dimension parameter; generally speaking, equal to distance between nose tip and outer eye corner
    face_turn: float # Measure of how far the face is turned sideways (*not* in radians, but close)
    face_tilt: float # Measure of how far the face is tilted up/down

    kid_score: Optional[int] # an estimate, based on metrics, whether this is a child or an adult (positive for child, negative for adult, 0 for uncertain)

    tilt: float

    def __init__(self):
        self.body_box = Box(0, 0, 0, 0)
        self.head_box = Box(0, 0, 0, 0)
        self.face_size = -1
        self.view = None
        self.keypoints = {}
        self.id = -1
        self.rot = 0
        self.head_leg_ratio = -1
        self.head_torso_ratio = -1
        self.head_body_ratio = -1
        self.kid_score = 0
        self.valid = True


    def keypoints_to_numpy(self):
        kp_row = np.zeros([len(dump_schema_keypoints), 3], dtype=np.float32)
        for k in self.keypoints:
            if not k in dump_schema_keypoints:
                print("ERROR: unexpected keypoint", k)
                continue
            idx = dump_schema_keypoints.index(k)
            kp_row[idx,0] = self.keypoints[k][0]
            kp_row[idx,1] = self.keypoints[k][1]
            kp_row[idx,2] = self.keypoints[k][2]
        return kp_row

    def to_numpy(self):
        if not hasattr(self, "face_turn"):
            self.face_turn = 0.0
        if not hasattr(self, "face_tilt"):
            self.face_tilt = 0.0

        v = [self.body_box.left, self.body_box.top, self.body_box.right, self.body_box.bottom,
            self.head_box.left, self.head_box.top, self.head_box.right, self.head_box.bottom]
#            [self.id, self.frame_num, self.rot, self.face_size, self.face_turn, self.face_tilt]
        v = np.array(v)
        v1 = self.view_transform().flatten()
        v2 = np.array([getattr(self, x, -1.0) for x in dump_schema_char_info])
        return np.concatenate([v, v1, v2], axis=0).astype(np.float32)

    def from_numpy(self, v, kp_array):
        b0, b1, b2, b3, h0, h1, h2, h3 = v[:8]
        if kp_array.shape[1]==3:
            sol = np.array(v[8:14]).reshape([2,3])
            for i,x in enumerate(dump_schema_char_info):
                if x=='age':
                    continue
                setattr(self, x, v[i+14])
        else:
            for i,x in enumerate(dump_schema_char_info):
                setattr(self, x, v[i+8])

        self.body_box = Box(b0,b1,b2,b3)
        self.head_box = Box(h0,h1,h2,h3)
        self.body_box.to_int()
        self.head_box.to_int()

        self.rot = int(self.rot)
        self.frame_num = int(self.frame_num)
        self.id = int(self.id)
        self.keypoints = {}
        self.view_keypoints = {}
        for j in range(len(dump_schema_keypoints)):
            w = kp_array[j,2]
            if w>0.1:
                x,y = kp_array[j][0], kp_array[j][1]
                self.keypoints[dump_schema_keypoints[j]] = (int(x), int(y), kp_array[j][2])
                if kp_array.shape[1]==3:
                    x_ = int(x*sol[0][0]+y*sol[0][1]+sol[0][2])
                    y_ = int(x*sol[1][0]+y*sol[1][1]+sol[1][2])
                    self.view_keypoints[dump_schema_keypoints[j]] = (int(x_), int(y_), kp_array[j][2])
                else:
                    self.view_keypoints[dump_schema_keypoints[j]] = (int(kp_array[j][3]), int(kp_array[j][4]), kp_array[j][2])
        self.sol = sol
        #kp_row = kp_array[row]


    def __repr__(self):
        s = "id=%d frame=%d" % (self.id, self.frame_num)
        if self.body_box is not None:
            s += " [%d..%d %d..%d]" % (self.body_box.left, self.body_box.right, self.body_box.top, self.body_box.bottom)

        s += " rot %d" % (int(self.rot))

        if hasattr(self, 'quality'):
            s += " q=" + str(self.quality)
        return s

    def dist(self, a, b):
        return distance(self.keypoints[a], self.keypoints[b])

    def vec(self, a, b):
        return vector(self.keypoints[a] if isinstance(a, str) else a, self.keypoints[b] if isinstance(b, str) else b)

    def view_transform(self):
        if hasattr(self, "view_transform_mat"):
            return self.view_transform_mat
        keys = list(self.keypoints.keys())
        v1 = [(self.keypoints[x][0],self.keypoints[x][1], 1.0) for x in keys]
        v2 = [(self.view_keypoints[x][0],self.view_keypoints[x][1]) for x in keys]
        sol = np.linalg.lstsq(v1,v2,rcond=None)
        #print(sol)
        self.view_transform_mat = sol[0].T
        return self.view_transform_mat

    def compute_ratios(self, annotate=False):
        self.face_size = -1
        self.torso_scale = -1
        self.head_limb_ratio = -1

        if annotate:
            print(self.keypoints)

        #torso = ["hip_l", "shoulder_l", "hip_r", "shoulder_r"]
        torso = ["chest_top", "hip_l", "hip_r"]
        if all([(x in self.keypoints) for x in torso]):
            torso_kp = [self.keypoints[x] for x in torso]
            torso_dim = 0.5*(distance(torso_kp[0], torso_kp[1]) + distance(torso_kp[0], torso_kp[2]))
            self.torso_scale = torso_dim

        """
        if not (('eye_outer_l' in self.keypoints) or ('eye_outer_r' in self.keypoints)):
            # If we don't have at least one eye, skip the character.
            if annotate:
                print("Can't compute face scale (no eyes)")
            return False
        if not ('nose_tip' in self.keypoints):
            # If we don't have nose tip, skip the character.
            if annotate:
                print("Can't compute face scale (no nose)")
            return False
        """

        face_scale = []
        face_turn_angle = None

        face_turn_predictions = []

        eye_l = None
        eye_r = None
        outer_l = False
        outer_r = False

        # We will use eye_outer_l/r if available, because they tend to be more accurate.
        if 'eye_l' in self.keypoints:
            eye_l = self.keypoints['eye_l']
        if 'eye_outer_l' in self.keypoints:
            eye_l = self.keypoints['eye_outer_l']
            outer_l = True
        if 'eye_r' in self.keypoints:
            eye_r = self.keypoints['eye_r']
        if 'eye_outer_r' in self.keypoints:
            eye_r = self.keypoints['eye_outer_r']
            outer_r = True

        face_mask = (1 if eye_l is not None else 0) + (2 if eye_r is not None else 0) + (4 if 'ear_l' in self.keypoints else 0) + (8 if 'ear_r' in self.keypoints else 0)

        self.face_proportion = None

        # Step 1. Estimate face turn angle. We collect multiple predictors and weight them.
        #  1. Angle eye_outer_l -> menton -> nose_tip - angle eye_outer_r -> menton -> nose_tip
        #  2. Function of the ratio betwen distances from nose_tip to eye_l and eye_r.
        #  3. Function of the ratio between lengths of (eye_l, eye_r) and the longer of (eye_l, ear_l), (eye_r, ear_r).
        #  4. Function of the ratio of (ear_l, eye_l) and (ear_r, eye_r) after projecting them onto the line eye_l -> eye_r (only if both ears are judged to be visible);
        #       otherwise, +/-1 depending on which ear is visible
        if all([x in self.keypoints for x in ('menton','eye_outer_l','eye_outer_r','nose_tip')]):
            vl = vector(self.keypoints["menton"], self.keypoints["eye_outer_l"])
            vr = vector(self.keypoints["menton"], self.keypoints["eye_outer_r"])
            vn = vector(self.keypoints["menton"], self.keypoints["nose_tip"])
            ve = vl*0.5+vr*0.5
            if np.linalg.norm(vn) > 0.0 and np.linalg.norm(vr) > 0.0 and np.linalg.norm(vl) > 0.0:
                face_turn_angle = angle(vn, vl) + angle(vn, vr)
                face_turn_predictions.append((face_turn_angle, 1.0))

            eye_distance = self.dist('eye_outer_l','eye_outer_r')
            self.face_proportion = eye_distance / np.linalg.norm(ve)

        if face_turn_angle is None and ('nose_tip' in self.keypoints and 'eye_outer_l' in self.keypoints and 'eye_outer_r' in self.keypoints):
            d1 = self.dist('nose_tip', 'eye_outer_l')
            d2 = self.dist('nose_tip', 'eye_outer_r')
            if d1 < d2:
                face_turn_angle = 2.0*(d1/d2-1.0) # negative; face turned to the left, distance to left eye is smaller
            else:
                face_turn_angle = -2.0*(d2/d1-1.0)
            face_turn_predictions.append((face_turn_angle, 0.5))
        #else:
        #    if annotate:
        #        print('Face angle undetermined', 'menton' in self.keypoints, 'eye_outer_l' in self.keypoints, 'eye_outer_r' in self.keypoints)

        #if face_turn_angle is None:
        #    face_turn_angle = 0.0

        if 'nose_tip' in self.keypoints:
            hidden_ear = False

            pred_face_turn_angle = None
            pred_face_turn_angle2 = None

            if (face_mask & 3) == 3:
                mid_eye = (eye_l[0]+eye_r[0])/2.0, (eye_l[1]+eye_r[1])/2.0
                vnm = self.vec('nose_tip', mid_eye)

                # Scenario 1: mild turn. Vectors eye_l -> ear_l and eye_r -> ear_r point in opposite directions. Use ratio of their lengths.
                # Scenario 2: severe turn. Both vectors point in the same direction. One of the ears is not really visible, and the model is guessing.

                if face_mask == 15:
                    vel = vector(eye_l, self.keypoints['ear_l'])
                    ver = vector(eye_r, self.keypoints['ear_r'])
                    if vel[0]*ver[0]+vel[1]*ver[1]>=0:
                        if np.linalg.norm(vel) > np.linalg.norm(ver):
                            cross = vel[0]*vnm[1] - vel[1]*vnm[0]
                        else:
                            cross = ver[0]*vnm[1] - ver[1]*vnm[0]
                        hidden_ear = True
                        side = (0 if cross<0 else 1)

                dee = distance(eye_l, eye_r) * (1 - (0.2 if outer_l else 0) - (0.2 if outer_r else 0))
                dl = None
                dr = None
                r2_l = None
                r2_r = None

                if 'ear_l' in self.keypoints:
                    dl = distance(eye_l, self.keypoints['ear_l']) * (1.25 if outer_l else 1.0)
                    r2_l = -0.8*(dee / dl - 1) + 0.2

                if 'ear_r' in self.keypoints:
                    dr = distance(eye_r, self.keypoints['ear_r']) * (1.25 if outer_r else 1.0)
                    r2_r = 0.8*(dee / dr - 1) - 0.2

                if not hidden_ear:
                    if dr is None:
                        side = 0
                    elif dl is None:
                        side = 1
                    else:
                        side = (0 if dl-dr>0 else 1)

                pred_face_turn_angle = r2_l if side==0 else r2_r
                if pred_face_turn_angle is not None:
                    face_turn_predictions.append((pred_face_turn_angle, 0.3))

                if face_mask == 15:
                    vee = vector(eye_l, eye_r).astype(np.float32)
                    len_vee = np.linalg.norm(vee)
                    if len_vee > 0.0:
                        vee /= len_vee
                        dlt = vel[0]*vee[0]+vel[1]*vee[1]
                        drt = ver[0]*vee[0]+ver[1]*vee[1]
                        if not hidden_ear: # scenario 1
                            if abs(dlt)<abs(drt):
                                pred_face_turn_angle2 = 0.6 * (abs(dlt/drt) - 1)
                            else:
                                pred_face_turn_angle2 = 0.6 * (- abs(drt/dlt) + 1)
                            #if face_turn_angle != 0.0:
                            #    print(face_turn_angle, pred_face_turn_angle, pred_face_turn_angle2, face_mask, hidden_ear)
                        else:
                            pred_face_turn_angle2 = -1.0 if side==1 else 1.0
                        face_turn_predictions.append((pred_face_turn_angle2, 0.5))

                #if face_turn_angle != 0.0:
                #    print(face_turn_angle, pred_face_turn_angle, pred_face_turn_angle2, face_mask, hidden_ear)

        if len(face_turn_predictions) == 0:
            if ("skull_top" in self.keypoints) and ('skull_base' in self.keypoints) and ('skull_back' in self.keypoints):
                self.face_size = 0.4*distance(self.keypoints["skull_base"],self.keypoints["skull_top"])
                self.face_tilt = 0.0
                v1 = self.vec("skull_base", "skull_back")
                v2 = self.vec("skull_base", "skull_top")
                self.face_turn = 3.14159 + angle(v1, v2)
                if annotate:
                    print("Fallback method 1: face size %.3f" % self.face_size)
                return True
            elif all([x in self.keypoints for x in ('ear_l','eye_outer_l','menton','nose_bridge')]):
                v1 = self.vec('menton','nose_bridge')
                v2 = self.vec('eye_outer_l','ear_l')
                self.face_tilt = 0.7*(angle(v1, v2)-2.12)
                if self.face_tilt<-1 or self.face_tilt>=1:
                    self.face_tilt = 0.0
                self.face_size = 0.37*(np.linalg.norm(v1)+np.linalg.norm(v2))
                v1n = v1 / np.linalg.norm(v1)
                v1t = np.array([-v1n[1],v1n[0]])
                #v2t = v2 - v1n*(v1n[0]*v2[0]+v1n[1]*v2[1]) # component orthogonal to menton-nose-bridge line
                ve = self.vec('nose_bridge','eye_outer_l')
                t1 = ve[0]*v1t[0] + ve[1]*v1t[1]
                t2 = v2[0]*v1t[0] + v2[1]*v1t[1]
                self.face_turn = -0.4 + math.atan(t2/t1)
                if annotate:
                    print("Fallback method 2: face size %.3f" % self.face_size)
                return True
            elif all([x in self.keypoints for x in ('ear_r','eye_outer_r','menton','nose_bridge')]):
                v1 = self.vec('menton','nose_bridge')
                v2 = self.vec('eye_outer_r','ear_r')
                self.face_tilt = 0.7*(angle(v1, v2) + 4.11)
                if self.face_tilt<-1 or self.face_tilt>=1:
                    self.face_tilt = 0.0
                self.face_size = 0.37*(np.linalg.norm(v1)+np.linalg.norm(v2))
                v1n = v1 / np.linalg.norm(v1)
                v1t = np.array([-v1n[1],v1n[0]])
                ve = self.vec('nose_bridge','eye_outer_r')
                t1 = ve[0]*v1t[0] + ve[1]*v1t[1]
                t2 = v2[0]*v1t[0] + v2[1]*v1t[1]
                self.face_turn = 0.4 - math.atan(t2/t1)
                if annotate:
                    print("Fallback method 2: face size %.3f" % self.face_size)
                return True
            else:
                if annotate:
                    print("No fallback methods apply, face size unknown")
                return False            
            if annotate:
                print("Failed to determine face orientation")
            return False

        face_turn_angle = sum([x[0]*x[1] for x in face_turn_predictions]) / sum([x[1] for x in face_turn_predictions])
        if annotate:
            for p,w in face_turn_predictions:
                if abs(p-face_turn_angle) > 0.3:
                    print("Warning: significant face angle prediction deviation:", face_turn_predictions)

        # Step 2. Estimate face tilt angle, using the angles ear_l -> eye_l -> eye_r and ear_r -> eye_r -> eye_l.
        face_tilt_angle = [None, None]
        mean_face_tilt_angle = 0.0

        face_tilt_predictions = [None, None, None]

        # positive tilt -> head tilted back (looking at the face from the bottom)
        if abs(face_turn_angle) < 0.3 and face_mask in (15, 15-4, 15-8):
            """
            vee = self.vec('eye_l', 'eye_r')
            vel = self.vec('eye_r', 'ear_l')
            ver = self.vec('eye_l', 'ear_r')
            print("tilt angle (left)", angle(vel, -vee))
            print("tilt angle (right)", angle(vee, ver))
            face_tilt_angle[0] = angle(vel, -vee) + 0.2
            face_tilt_angle[1] = angle(vee, ver) + 0.2
            if abs(face_tilt_angle[0])<math.pi/2 and abs(face_tilt_angle[1])<math.pi/2 and abs(face_tilt_angle[0]-face_tilt_angle[1]) < 0.5:
                mean_face_tilt_angle = (face_tilt_angle[0] + face_tilt_angle[1]) / 2.0
                face_tilt_predictions[0] = mean_face_tilt_angle
            elif face_mask==15-4 or face_mask==15-8:
            """
            vee = self.vec(eye_l, eye_r)
            preds = []
            if 'ear_l' in self.keypoints:
                vel = self.vec(eye_r, 'ear_l')
                #print("tilt angle (left)", angle(vel, -vee))
                pred = angle(vel, -vee) + 0.2
                #mean_face_tilt_angle = angle(vel, -vee) + 0.2
                if abs(pred)<math.pi/2:
                    face_tilt_predictions[0] = pred
                    preds.append(pred)
            if 'ear_r' in self.keypoints:
                ver = self.vec(eye_l, 'ear_r')
                #print("tilt angle (right)", angle(vee, ver))
                pred = angle(vee, ver) + 0.2
                if abs(pred)<math.pi/2:
                    face_tilt_predictions[0] = pred
                    preds.append(pred)
            if len(preds)>0:
                mean_face_tilt_angle = sum(preds)/len(preds)

        fine_face_kps = ('nose_tip', 'eye_outer_l','eye_outer_r','ear_l','ear_r')
        fine_face_mask = [x in self.keypoints for x in fine_face_kps]
        fine_face_mask = sum([(1<<x) for x in range(5) if fine_face_mask[x]])

        # We can compute face tilt if we see both outer eye corners, nose tip, and at least one ear
        if fine_face_mask==31 or fine_face_mask==31-16 or fine_face_mask==31-8:
            vee = self.vec('eye_outer_l', 'eye_outer_r')
            preds = []
            if 'ear_l' in self.keypoints:
                vel = -self.vec('nose_tip', 'ear_l')
                pred = angle(vee, vel)
                if annotate:
                    print("tilt angle2 (left)", pred)
                preds.append(pred)
            if 'ear_r' in self.keypoints:
                ver = self.vec('nose_tip', 'ear_r')
                pred = -angle(vee, ver)
                if annotate:
                    print("tilt angle2 (right)", pred)
                preds.append(pred)
            mean_face_tilt_angle = sum(preds)/len(preds)
            if 'ear_l' in self.keypoints and 'ear_r' in self.keypoints:
                vel = vel / np.linalg.norm(vel.astype(float))
                ver = ver / np.linalg.norm(ver.astype(float))
                if vel[0]*ver[0]+vel[1]*ver[1] > 0.2:
                    # nose->ear vectors point in the same direction.
                    # This is exceedingly unlikely to happen in a real photo (except perhaps in a straight-down view)
                    # However, it's quite common in unchecked autodetect results in case of profile view, where the NN simply puts ear_l and ear_r in the visible ear 
                    if annotate:
                        print("Resetting tilt angle (fail condition 1)")
                    mean_face_tilt_angle = 0.0
            if len(preds)>1 and abs(preds[0]-preds[1])>0.5:
                if annotate:
                    print("Resetting tilt angle (fail condition 2)")
                mean_face_tilt_angle = 0.0

                    

        """
        if all([x in self.keypoints for x in ]):
            vee = self.vec('eye_outer_l', 'eye_outer_r')
            vel = self.vec('eye_outer_r', 'ear_l')
            ver = self.vec('eye_outer_l', 'ear_r')
            print("# tilt angle (left)", angle(vel, -vee))
            print("# tilt angle (right)", angle(vee, ver))
            face_tilt_angle[0] = angle(vel, -vee) + 0.2
            face_tilt_angle[1] = angle(vee, ver) + 0.2
            if abs(face_tilt_angle[0])<math.pi/2 and abs(face_tilt_angle[1])<math.pi/2 and abs(face_tilt_angle[0]-face_tilt_angle[1]) < 0.5:
                mean_face_tilt_angle = (face_tilt_angle[0] + face_tilt_angle[1]) / 2.0
        elif all([x in self.keypoints for x in 'eye_outer_l','eye_outer_r','ear_l']):
            vee = self.vec('eye_outer_l', 'eye_outer_r')
            vel = self.vec('eye_outer_r', 'ear_l')
            print("# tilt angle (left)", angle(vel, -vee))
            mean_face_tilt_angle = angle(vel, -vee) + 0.2
        elif all([x in self.keypoints for x in 'eye_outer_l','eye_outer_r','ear_r']):
            vee = self.vec('eye_outer_l', 'eye_outer_r')
            ver = self.vec('eye_outer_l', 'ear_r')
            print("# tilt angle (right)", angle(vee, ver))
            mean_face_tilt_angle = angle(vee, ver) + 0.2
        """

        """
        if abs(face_turn_angle) < 0.3 and face_mask==15:
            vee = self.vec('eye_l', 'eye_r')
            vel = self.vec('eye_r', 'ear_l')
            ver = self.vec('eye_l', 'ear_r')
            print("tilt angle (left)", angle(vel, -vee))
            print("tilt angle (right)", angle(vee, ver))
            face_tilt_angle[0] = angle(vel, -vee) + 0.2
            face_tilt_angle[1] = angle(vee, ver) + 0.2
            if abs(face_tilt_angle[0])<math.pi/2 and abs(face_tilt_angle[1])<math.pi/2 and abs(face_tilt_angle[0]-face_tilt_angle[1]) < 0.5:
                mean_face_tilt_angle = (face_tilt_angle[0] + face_tilt_angle[1]) / 2.0
        """
        if annotate:
            print("Face angles:", face_turn_angle, mean_face_tilt_angle)
            print("Visibility:", [
                'brow_center' in self.keypoints,
                'eye_outer_l' in self.keypoints,
                'eye_outer_r' in self.keypoints,
                'ear_l' in self.keypoints,
                'ear_r' in self.keypoints,
                'menton' in self.keypoints,
                'nose_tip' in self.keypoints
            ])

        #face_proportion_1
        face_scale_predictions = [None, None, None, None, None, None]

        """
        Next, we try to estimate face size using several predictors.

        # * 1.15x distance from nose tip to brow center
        # * 0.48x distance from menton (chin) to brow center
        # * 1.0x distance from nose tip to outer eye corners
        # * 0.64x distance between outer eye corners
        # * 0.7x distance from nose tip to ear (projected to the face plane)

        # Each predictor is adjusted and possibly discarded based on estimated face turn/tilt angles.

        # All the various magic numbers are tweaked to maximize correlation between measurements in the wild dataset.
        """

        if 'nose_tip' in self.keypoints and 'brow_center' in self.keypoints:
            face_scale_predictions[0] = distance(self.keypoints['nose_tip'], self.keypoints['brow_center']) * 1.15
            face_scale.append(face_scale_predictions[0])

        if 'menton' in self.keypoints and 'brow_center' in self.keypoints:
            face_scale_predictions[1] = distance(self.keypoints['menton'], self.keypoints['brow_center']) * 0.48 / (1.0 - 0.2*mean_face_tilt_angle)
            face_scale.append(face_scale_predictions[1])

        if 'eye_outer_l' in self.keypoints and face_turn_angle>-0.3:
            d_el_n = distance(self.keypoints['eye_outer_l'], self.keypoints['nose_tip'])
            if annotate:
                print("Left eye-nose distance:", d_el_n, "face turn angle:", face_turn_angle, "Estimated face scale", d_el_n * (1.0 - face_turn_angle if face_turn_angle<0.0 else 1.0))
            if face_turn_angle < 0.0:
                d_el_n *= 1.0 - face_turn_angle
            if face_turn_angle > 0.5: # face is turned hard to the right (presumably,right side of the face is obscured), so, eye-nose distance starts to contract
                d_el_n *= 1.0 + 2.0*(face_turn_angle-0.5)

            d_el_n *= 1.0 - 0.1*mean_face_tilt_angle

            face_scale_predictions[2] = d_el_n
            face_scale.append(d_el_n)

        if 'eye_outer_r' in self.keypoints and face_turn_angle<0.3:
            d_er_n = distance(self.keypoints['eye_outer_r'], self.keypoints['nose_tip'])
            if annotate:
                print("Right eye-nose distance:", d_er_n, "face turn angle:", face_turn_angle, "Estimated face scale", d_er_n * (1.0 + face_turn_angle if face_turn_angle>0.0 else 1.0))
            if face_turn_angle > 0.0:
                d_er_n *= 1.0 + face_turn_angle
            if face_turn_angle < -0.5:
                d_er_n *= 1.0 + 2.0*(-face_turn_angle-0.5)

            d_er_n *= 1.0 - 0.1*mean_face_tilt_angle
            face_scale_predictions[3] = d_er_n
            face_scale.append(d_er_n)

        if 'eye_outer_l' in self.keypoints and 'eye_outer_r' in self.keypoints and abs(face_turn_angle)<0.5:
            d_el_er = distance(self.keypoints['eye_outer_l'], self.keypoints['eye_outer_r'])
            pred = d_el_er*0.64*(1+face_turn_angle*face_turn_angle)
            if annotate:
                print("Eye-eye distance:", d_el_er, "face turn angle:", face_turn_angle, "Estimated face scale", pred)
            face_scale_predictions[4] = pred
            face_scale.append(pred)

        if ("ear_l" in self.keypoints) or ("ear_r" in self.keypoints):
            d1 = 0.8 * distance(self.keypoints['ear_l'], self.keypoints['nose_tip']) if ('ear_l' in self.keypoints) else 0.0
            if face_turn_angle >= 0.0:
                t = max(0,min(0.5, face_turn_angle))
                d1 /= 1. + 0.6*t
            d2 = 0.8 * distance(self.keypoints['ear_r'], self.keypoints['nose_tip']) if ('ear_r' in self.keypoints) else 0.0
            if face_turn_angle <= 0.0:
                t = max(0,min(0.5, -face_turn_angle))
                d2 /= 1. + 0.6*t

            if ("ear_l" in self.keypoints) and ("ear_r" in self.keypoints):
                wl = self.keypoints['ear_l'][2]
                wr = self.keypoints['ear_r'][2]

                if face_turn_angle == 0.0:
                    if annotate:
                        print("Both ears visible, ear-nose estimated face scale", d1 if wl>wr else d2)
                    pred = (d1 if wl>wr else d2)
                    face_scale_predictions[5] = pred
                    face_scale.append(pred)
                else:
                    #if abs(face_turn_angle)>0.20:
                    #    ear_weight_check = (wl>wr if face_turn_angle > 0.0 else wr>wl)
                    #    print("Ear weight check", "PASS" if ear_weight_check else "FAIL", face_turn_angle, wl, wr)
                    # If the face is turned, we can only actually _see_ one ear; the NN makes an educated guess as to the location of the other
                    if annotate:
                        print("Both ears visible, ear-nose estimated face scale", d1 if face_turn_angle>0.0 else d2)
                    pred = (d1 if face_turn_angle>0.0 else d2)
                    face_scale_predictions[5] = pred
                    face_scale.append(pred)
            else:
                #if abs(face_turn_angle)>0.20:
                #    ear_presence_check = ('ear_l'  if face_turn_angle > 0.0 else 'ear_r') in self.keypoints
                #    print("Ear presence check", "PASS" if ear_presence_check else "FAIL", face_turn_angle)
                if annotate:
                    print("One ear visible, ear-nose estimated face scale", max(d1,d2))
                pred = max(d1, d2)
                face_scale_predictions[5] = pred
                face_scale.append(pred)

        if annotate:
            print(face_scale_predictions)
        if len(face_scale) == 0:
            return False
        face_scale.sort()

        self.face_size = np.mean(face_scale)
        self.face_tilt = mean_face_tilt_angle
        self.face_turn = face_turn_angle

        #self.face_box_ratio = (self.body_box[3]-self.body_box[2])/self.face_size

        self.head_leg_ratio = -1.0
        self.head_torso_ratio = -1.0
        self.head_body_ratio = -1.0

        self.upright = False

        self.sitting = False
        if all([(x in self.keypoints) for x in ["shoulder_l", "hip_l", "knee_l"]]):
            v_torso1 = vector(self.keypoints["shoulder_l"], self.keypoints["hip_l"])
            v_thigh_l = vector(self.keypoints["hip_l"], self.keypoints["knee_l"])
            self.sitting = cos_angle(v_torso1, v_thigh_l) < 0.6
            #print(cos_angle(v_torso1, v_thigh_l))
        if all([(x in self.keypoints) for x in ["shoulder_r", "hip_r", "knee_r"]]):
            v_torso1 = vector(self.keypoints["shoulder_r"], self.keypoints["hip_r"])
            v_thigh_l = vector(self.keypoints["hip_r"], self.keypoints["knee_r"])
            self.sitting = self.sitting or (cos_angle(v_torso1, v_thigh_l) < 0.6)
            #print(cos_angle(v_torso1, v_thigh_l))

        if all([(x in self.keypoints) for x in ["shoulder_l", "shoulder_r", "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "chest_top"]]):
            v_torso1 = vector(self.keypoints["shoulder_l"], self.keypoints["hip_l"])
            v_torso2 = vector(self.keypoints["shoulder_r"], self.keypoints["hip_r"])
            v_thigh_l = vector(self.keypoints["hip_l"], self.keypoints["knee_l"])
            v_thigh_r = vector(self.keypoints["hip_r"], self.keypoints["knee_r"])
            v_ankle_l = vector(self.keypoints["knee_l"], self.keypoints["ankle_l"])
            v_ankle_r = vector(self.keypoints["knee_r"], self.keypoints["ankle_r"])
            len_ankle_l = np.linalg.norm(v_ankle_l)
            len_ankle_r = np.linalg.norm(v_ankle_r) 
            if len_ankle_l > 0.0 and len_ankle_r > 0.0:
                leg_ratio_l = np.linalg.norm(v_thigh_l)/len_ankle_l
                leg_ratio_r = np.linalg.norm(v_thigh_r)/len_ankle_r
                self.upright = (cos_angle(v_torso1, v_thigh_l) > 0.75 and cos_angle(v_thigh_l, v_ankle_l) > 0.75 and cos_angle(v_thigh_r, v_ankle_r) > 0.75) \
                    and (leg_ratio_l>=0.8 and leg_ratio_l<=1.2) \
                    and (leg_ratio_r>=0.8 and leg_ratio_r<=1.2)

                if self.upright:
                    self.head_body_ratio = 0.5 * (self.dist("chest_top","knee_l") + self.dist("knee_l","ankle_l") + self.dist("chest_top", "knee_r") + self.dist("knee_r","ankle_r")) / self.face_size

        #head_triangle = ["menton", "eye_outer_l", "eye_outer_r"]
        #shoulders = ["shoulder_l", "shoulder_r", "elbow_l", "elbow_r"]

        limbs=[("knee_l", "ankle_l"), ("knee_r","ankle_r"), ("hip_l","knee_l"), ("hip_r","knee_r"),
        ("shoulder_l","elbow_l"),("elbow_l","wrist_l"),("shoulder_r","elbow_r"),("elbow_r","wrist_r"),
        ]

        """
        max_limb = -1.0
        for a,b in limbs:
            if (a in self.keypoints) and (b in self.keypoints):
                max_limb = max(max_limb, distance(self.keypoints[a], self.keypoints[b]))
        if max_limb>0.0:
            self.head_limb_ratio = self.face_size / max_limb
        """

        legs = ["knee_l", "ankle_l", "knee_r", "ankle_r"]
        if all([(x in self.keypoints) for x in legs]):
            leg_kp = [self.keypoints[x] for x in legs]
            leg_dim = max(distance(leg_kp[0], leg_kp[1]), distance(leg_kp[2], leg_kp[3]))
            #print("Head ankle ratio", self.face_size/leg_dim)
            self.head_leg_ratio = self.face_size/leg_dim

        femurs = ["knee_l", "hip_l", "knee_r", "hip_r"]
        if all([(x in self.keypoints) for x in femurs]):
            leg_kp = [self.keypoints[x] for x in femurs]
            d1 = distance(leg_kp[0], leg_kp[1])
            d2 = distance(leg_kp[2], leg_kp[3])
            if d1>0.8*d2 and d1<1.25*d2:
                leg_dim = (d1+d2)*0.5
            else:
                leg_dim = max(d1, d2)
            ratio = self.face_size/leg_dim
            #print("Head femur ratio", ratio)
            if ratio < self.head_leg_ratio or self.head_leg_ratio < 0:
                self.head_leg_ratio = ratio

        if self.torso_scale > 0.0:
            self.head_torso_ratio = self.face_size/self.torso_scale

        self.kid_score = 0

        scaled_ratios = [0.0, 0.0, 0.0, 0.0]

        head_body_scores=[
            -3.083, #14
            -3.769, #15
            -3.320, #16
            -1.654, #17
            -0.550, #18
            0.086, #19
            0.633, #20
            1.275, #21
            1.258, #22
            1.592, #23
            1.059, #24
        ]
        if self.upright:
            i = max(14,min(24, int(math.floor(self.head_body_ratio))))
            self.kid_score -= head_body_scores[i-14]
            scaled_ratios[0] = self.head_body_ratio - 19.0

        head_leg_scores=[
            0.565, #10
            0.615, #11
            0.937, #12
            1.018, #13
            1.173, #14
            0.959, #15
            0.374, #16
            0.031, #17
            -0.227, #18
            -0.719, #19
            -1.493, #20
            -2.113, #21
            -2.817, #22
            -3.224, #23
            -3.160, #24
        ]      
        if self.head_leg_ratio >= 0.0 and not self.sitting:
            i = max(10, min(24, int(math.floor(self.head_leg_ratio*100))))
            self.kid_score -= head_leg_scores[i-10]
            scaled_ratios[1] = self.head_leg_ratio*100 - 17.0
            #if self.head_leg_ratio > 0.20:
            #    self.kid_score += 1
            #elif self.head_leg_ratio < 0.18:
            #    self.kid_score += 1

        head_torso_scores=[
            1.013, # 8
            1.220, # 9
            1.054, # 10
            0.228, # 11
            -0.668, # 12
            -1.207, # 13
            -1.218, # 14
            -0.806, # 15
            -0.458, # 16
            -0.739, # 17
            -1.335, # 18
            -1.966, # 19
            -3.466, # 20
        ]

        if self.head_torso_ratio >= 0.0:
            i = max(8, min(20, int(math.floor(self.head_torso_ratio*100))))
            scaled_ratios[2] = self.head_torso_ratio*100 - 11.3
            self.kid_score -= head_torso_scores[i-8]
            #if self.head_torso_ratio >= 0.14:
            #    self.kid_score +=1
            #elif self.head_torso_ratio <= 0.12:
            #    self.kid_score -= 1

        if self.face_proportion is not None:
            scaled_ratios[3] = (self.face_proportion - 0.85)*100.0

        """
        if all([x in self.keypoints for x in ('ear_l','eye_outer_l','menton','nose_bridge')]):
            v1 = self.vec('menton','nose_bridge')
            v2 = self.vec('eye_outer_l','ear_l')
            pred_face_tilt = 0.7*(angle(v1, v2)-2.12)
            pred_face_size = 0.37*(np.linalg.norm(v1)+np.linalg.norm(v2))
            v1n = v1 / np.linalg.norm(v1)
            v1t = np.array([-v1n[1],v1n[0]])
            #v2t = v2 - v1n*(v1n[0]*v2[0]+v1n[1]*v2[1]) # component orthogonal to menton-nose-bridge line
            ve = self.vec('nose_bridge','eye_outer_l')
            t1 = ve[0]*v1t[0] + ve[1]*v1t[1]
            t2 = v2[0]*v1t[0] + v2[1]*v1t[1]
            pred_face_turn = -0.4 + math.atan(t2/t1)

            print(self.face_size, pred_face_size, self.face_tilt, pred_face_tilt, self.face_turn, pred_face_turn)

        if all([x in self.keypoints for x in ('ear_r','eye_outer_r','menton','nose_bridge')]):
            v1 = self.vec('menton','nose_bridge')
            v2 = self.vec('eye_outer_r','ear_r')
            pred_face_tilt = 0.7*(angle(v1, v2) + 4.11)
            if pred_face_tilt<-1 or pred_face_tilt>=1:
                pred_face_tilt = 0.0
            pred_face_size = 0.37*(np.linalg.norm(v1)+np.linalg.norm(v2))
            v1n = v1 / np.linalg.norm(v1)
            v1t = np.array([-v1n[1],v1n[0]])
            #v2t = v2 - v1n*(v1n[0]*v2[0]+v1n[1]*v2[1]) # component orthogonal to menton-nose-bridge line
            ve = self.vec('nose_bridge','eye_outer_r')
            t1 = ve[0]*v1t[0] + ve[1]*v1t[1]
            t2 = v2[0]*v1t[0] + v2[1]*v1t[1]
            pred_face_turn = 0.4 - math.atan(t2/t1)

            #print(self.face_size, pred_face_size, self.face_tilt, pred_face_tilt, self.face_turn, pred_face_turn)
        """
        return True

    def global_motion(self, H, debug=False):
        #print(H)
        cs = corners(self.body_box)
        cs = [np.dot(H, np.array([c[0], c[1], 1.0])) for c in cs]
        #print(cs)
        cs = [(int(x[0]/x[2]),int(x[1]/x[2])) for x in cs]
        #print(cs)
        #print("Projecting motion from", self.body_box, "to", (cs[0][0], cs[1][0], cs[0][1], cs[2][1]))
        self.body_box = Box(left=cs[0][0], right=cs[1][0], top=cs[0][1], bottom=cs[2][1])
        new_keypoints = {}
        for k in self.keypoints:
            x, y, w = self.keypoints[k]
            x_, y_, z_ = np.dot(H, np.array([x, y, 1.0]))
            x_ = x_ / z_
            y_ = y_ / z_
            new_keypoints[k] = (x_,y_,w)
            if debug:
                if w > 0.1:
                    print(k, x, y, "=>", x_, y_)
        self.keypoints = new_keypoints


    def match(self, view, tol, annotate):
        #if self.rot != view.rot:
        #    return None
        #frame_gap = view.frame_num-(self.frame_num+1)
        if self.torso_scale > 0.0 and view.torso_scale > 0.0:
            if self.torso_scale > 2.0*view.torso_scale or self.torso_scale < 0.5*view.torso_scale:
                return None
        if self.torso_scale > 0.0 or view.torso_scale > 0.0:
            torso = ["hip_l", "shoulder_l", "hip_r", "shoulder_r"]
            if all([(x in self.keypoints) for x in torso]):
                torso_kp = [self.keypoints[x] for x in torso]
                torso_dim = 0.5*(distance(torso_kp[0], torso_kp[1]) + distance(torso_kp[2], torso_kp[3]))
                if annotate:
                    print("Torso keypoints:", torso_kp)
                    print("Torso dimensions:", distance(torso_kp[0], torso_kp[1]), distance(torso_kp[2], torso_kp[3]))
            max_disp = (self.torso_scale if (self.torso_scale>0) else view.torso_scale) * 0.5
            if annotate:
                print("Tolerance: %.1f (torso size based)" % max_disp)
        elif self.face_size > 0.0 or view.face_size > 0.0:
            max_disp = (self.face_size if (self.face_size > 0.0) else view.face_size) * 2.0
            if annotate:
                print("Tolerance: %.1f (face size based)" % max_disp)
        else:
            max_disp = min(self.body_box.width, self.body_box.height)
            if annotate:
                print("Tolerance: %.1f (box based)" % max_disp)
        max_disp *= tol

        principals = ['nose_tip', 'shoulder_l', 'shoulder_r', 'ear_l', 'ear_r', 'chest_top', 'hip_l', 'hip_r', 'knee_l', 'knee_r', 'elbow_l', 'elbow_r']
        mask = [int(x in self.keypoints) for x in principals]
        mask2 = [int(x in view.keypoints) for x in principals]
        agreement = [(mask[i] and mask2[i]) for i in range(len(mask))]
        if annotate:
            print(sum(mask), sum(mask2), sum(agreement))
        n_close = 0
        v = []
        if sum(mask)>=4 and sum(mask2) >= 4 and sum(agreement) >= 2:
            #if annotate:
            #    print("Keypoint-based matching")
            delta = 0
            min_error = 10*max_disp
            for i in range(len(mask)):
                if mask[i] and mask2[i]:
                    d = distance(self.keypoints[principals[i]], view.keypoints[principals[i]])
                    if annotate:
                        print(principals[i], self.keypoints[principals[i]], view.keypoints[principals[i]], d)
                    delta += d
                    min_error = min(min_error, d)
                    v.append(d)
                    n_close += (1 if d<max_disp else 0)
            v.sort()
            if annotate:
                print("Close points:", n_close, "of", sum(agreement), "mean error", sum(v[:-1])/(len(v)-1.))
            if n_close >= sum(agreement)/2.:
                return sum(v[:-1])/(len(v)-1.)
            #if max_error < max_disp:
            #    return delta / sum(agreement)

            #if mean_error < max_disp and min_error < 0.5*max_disp:
            #    return mean_error

            return None
        return None
        """
        #if annotate:
        #    print("Bounding-box based matching")
        # box is (left,right,top,bottom)
        c1 = corners(self.body_box)
        c2 = corners(view.body_box)
        corner_distances = [math.sqrt((c1[i][0]-c2[i][0])**2 + (c1[i][1]-c2[i][1])**2) for i in range(4)]

        delta = sum(corner_distances)
        if max(corner_distances) < max_disp:
            return delta
        return None
        """

    def straighten(self, im, annotate=False):
        # The character may be tilted (the camera is not always vertical).
        if all([x in self.keypoints for x in ('chest_top', 'hip_l', 'hip_r')]):
            # We can use the hips and the nose to estimate the tilt.
            v1 = vector(self.keypoints['chest_top'], self.keypoints['hip_l'])
            v2 = vector(self.keypoints['chest_top'], self.keypoints['hip_r'])
            axis = -0.5*(v1+v2)
            if annotate:
                print("chest-hip vector", axis)
            # this should be straight up/down (x-component 0) for zero tilt
            tilt = -math.atan2(axis[0], axis[1])
        elif all([x in self.keypoints for x in ('spine_top', 'hip_l', 'hip_r')]):
            v1 = vector(self.keypoints['spine_top'], self.keypoints['hip_l'])
            v2 = vector(self.keypoints['spine_top'], self.keypoints['hip_r'])
            axis = -0.5*(v1+v2)
            if annotate:
                print("spine_top-hip vector", axis)
            tilt = -math.atan2(axis[0], axis[1])
        elif all([x in self.keypoints for x in ('eye_l', 'eye_r')]):
            v = vector(self.keypoints['eye_l'], self.keypoints['eye_r'])
            if annotate:
                print("eye l-r vector", v)
            tilt = math.atan2(v[1], v[0])
        else:
            if annotate:
                 print("Straighten fail (not enough keypoints)")
                 for x in ('chest_top', 'hip_l', 'hip_r', 'eye_l', 'eye_r'):
                    print(x, x in self.keypoints)
            #self.tilt = 0
            self.tilt = self.rot*(math.pi/2.)
            return
        if annotate:
            print("tilt", tilt)

        if im is None:
            if abs(tilt) < 0.05:# or abs(tilt) > 1.0:
                self.tilt = 0
            else:
                self.tilt = tilt
            return

        if abs(tilt) < 0.05:# or abs(tilt) > 1.0:
#            if abs(tilt) > 1.0:
            self.tilt = 0

            if annotate and (self.view is not None):
                disp = np.copy(self.view, order="C")
                #print(type(disp))
                #print(disp.shape)
                self.draw(disp)
                
                if disp.shape[0]>=1000:
                    disp = cv.resize(disp, (disp.shape[1]//2, disp.shape[0]//2))
                cv.imshow("Aligner", disp)
                if cv.waitKey(-1)==27:
                    exit(0)
        else:
            self.tilt = tilt
            box = self.body_box
            if annotate:
                print("Recorded box", self.body_box)
            # We tilt the bounding box by the angle of the tilt, and expand it so that it includes the original box.
            center = (box.left+box.right)/2, (box.top+box.bottom)/2
            # affine transform matrix that rotates the image around the center by the tilt angle:
            w = box.width
            h = box.height

            c = math.cos(tilt)
            s = math.sin(tilt)

            corner1 = [w*c+h*s, -w*s+h*c]
            corner2 = [-w*c+h*s, -w*s-h*c]
            w_ = int(max(abs(corner1[0]), abs(corner2[0])))
            h_ = int(max(abs(corner1[1]), abs(corner2[1])))

            w_ = (w_ + 63) & ~63

            if annotate:
                print("New shape:", w_, h_)

            #H = [ [c, -s, ...], [s, c, ...]
            #]

            m11 = c
            m12 = -s
            m21 = s
            m22 = c

            #print("Center", center, "tilt", tilt)

            # gpu_warp_affine does:
            #  out[x,y] = in[m11*x + m12*y + m13, m21*x + m22*y + m23]

            # I want old box center to be at the center of the new image:
            # out[w_/2, h_/2] = in[box[0]+w/2, box[2]+h/2]

            # so, 
            # box[0]+w/2 = m11*(w_/2) + m12*(h_/2) + m13
            # box[2]+h/2 = m21*(w_/2) + m22*(h_/2) + m23

            m13 = box.left+w/2 - (m11*(w_/2) + m12*(h_/2))
            m23 = box.top+h/2 - (m21*(w_/2) + m22*(h_/2))

            H = [[m11,m12,m13],[m21,m22,m23]]

            #print(w_, h_, H)
            """
            old_image = im.cpu().numpy()[box[2]:box[3],box[0]:box[1]]
            self.draw(old_image)
            if old_image.shape[0]<1000:
                disp = old_image
            else:
                disp = cv.resize(old_image, (old_image.shape[1]//2, old_image.shape[0]//2))
            cv.imshow("Aligner", disp)
            if cv.waitKey(-1)==27:
                exit(0)
            """

            """
            new_image = gpu_warp_affine(im, H, (w_, h_), bilinear=False)
            new_image_b = gpu_warp_affine(im, H, (w_, h_), bilinear=True)
            """

            for k in self.view_keypoints:
                x,y,wt = self.keypoints[k]
                x_ = int((x-m13)*c + (y-m23)*s)
                y_ = int(-(x-m13)*s + (y-m23)*c)
                if annotate:
                    print(k, x,y, "=>", x_,y_)
                self.view_keypoints[k] = (x_,y_,wt)
            """
            nearest_face = get_face(new_image, self, annotate=False)
            bilinear_face = get_face(new_image_b, self, annotate=False)
            cv.imshow("Aligner", cv.resize(nearest_face, (1024,1024)))
            cv.waitKey(-1)
            cv.imshow("Aligner", cv.resize(bilinear_face, (1024,1024)))
            cv.waitKey(-1)
            # conservatively crop
            """
            new_image = gpu_warp_affine(im, H, (w_, h_), bilinear=True, alpha=False)
            #print("Initial straightened image:", new_image.shape)

            new_box = bounding_box(self.view_keypoints.values())

            if annotate:
                print("Bounding box for transformed keypoints:", new_box)

            pad = max(50., 0.1*max(new_box.width, new_box.height))

            cuts = [0,0,0,0]
            #if 'nose_tip' in self.view_keypoints:
            cuts[0] = int(max(0, new_box.left - pad)) # left
            cuts[1] = int(max(0, new_box.top - pad)) # top
            cuts[2] = int(max(0, new_image.shape[1] - new_box.right - pad))
            if 'ankle_l' in self.keypoints or 'ankle_r' in self.keypoints:
                cuts[3] = int(max(0, new_image.shape[0] - new_box.bottom - pad))
            if annotate:
                print("Cuts", cuts)
            #if top_cut > 0.0:
            #    top_cut = int(top_cut)
            self.view_keypoints = {x: (int(self.view_keypoints[x][0]-cuts[0]), int(self.view_keypoints[x][1]-cuts[1]), self.view_keypoints[x][2]) for x in self.view_keypoints}
            #print("New bounding box:", new_box)
            new_image = new_image[cuts[1]:, cuts[0]:, :]
            if cuts[2]>0:
                new_image = new_image[:,:-cuts[2],:]
            if cuts[3]>0:
                new_image = new_image[:-cuts[3],:,:]
            #print("Trimming", cuts)
            #cv.imshow("Aligner", new_image)
            #cv.waitKey(-1)
            self.view = new_image
            #if annotate:
            #    new_image = np.copy(new_image, order="C")
            #    self.draw(new_image)
            #    
            #    if new_image.shape[0]<1000:
            #        disp = new_image
            #    else:
            #        disp = cv.resize(new_image, (new_image.shape[1]//2, new_image.shape[0]//2))
            #    cv.imshow("Aligner", disp)
            #    if cv.waitKey(-1)==27:
            #        exit(0)

    def draw(self, im, scale=2):
        for link in alphapose_links_torso:
            if link[0] in self.view_keypoints and link[1] in self.view_keypoints:
                x1, y1, _ = self.view_keypoints[link[0]]
                x2, y2, _ = self.view_keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (0,255,0), scale)

        for link in alphapose_links_head_core:
            if link[0] in self.view_keypoints and link[1] in self.view_keypoints:
                x1, y1, _ = self.view_keypoints[link[0]]
                x2, y2, _ = self.view_keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (0,0,255), scale)


        for link in alphapose_links_head:
            if link[0] in self.view_keypoints and link[1] in self.view_keypoints:
                x1, y1, _ = self.view_keypoints[link[0]]
                x2, y2, _ = self.view_keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (255,0,0), scale)

        for kp in self.view_keypoints:
            x,y, wt = self.view_keypoints[kp]
            if x>=0 and x<im.shape[1]-4 and y>=0 and y<im.shape[0]-4:
                im[y:min(y+scale*2,im.shape[0]), x:min(x+scale*2,im.shape[1]), :] = (255,0,int(wt*255))

    def draw_full(self, im, scale=4):
        for link in alphapose_links_torso:
            if link[0] in self.keypoints and link[1] in self.keypoints:
                x1, y1, _ = self.keypoints[link[0]]
                x2, y2, _ = self.keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (0,255,0), scale)

        for link in alphapose_links_head_core:
            if link[0] in self.keypoints and link[1] in self.keypoints:
                x1, y1, _ = self.keypoints[link[0]]
                x2, y2, _ = self.keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (0,0,255), scale)


        for link in alphapose_links_head:
            if link[0] in self.keypoints and link[1] in self.keypoints:
                x1, y1, _ = self.keypoints[link[0]]
                x2, y2, _ = self.keypoints[link[1]]
                cv.line(im, (x1,y1), (x2,y2), (255,0,0), scale)

        for kp in self.keypoints:
            x,y, wt = self.keypoints[kp]
            if x>=0 and x<im.shape[1]-scale*2 and y>=0 and y<im.shape[0]-scale*2:
                im[y:min(y+scale*2,im.shape[0]), x:min(x+scale*2,im.shape[1]), :] = (255,0,int(wt*255))

        draw_bounding_box(im, self.body_box, color=(0,0,0), w=scale)
        draw_bounding_box(im, self.head_box, color=(0,0,0), w=scale)

    def predict_location(self, im_w, im_h, debug=False, pad_factor=0.166, bounds_check = True):
        cs = math.cos(self.tilt)
        ss = math.sin(self.tilt)
        kps = []
        for kp in self.keypoints:
            #print(kp)
            x, y, wt = self.keypoints[kp]
            if wt<0.01:
                continue
            #x -= im_w/2.
            #y -= im_h/2.
            x_ = cs*x + ss*y
            y_ = - ss*x + cs*y
            kps.append((x_, y_))

        box = bounding_box(kps)
        if debug:
            print("Initial bounding box:", box)
        pad_w = box.width * pad_factor
        pad_h = box.height * pad_factor
        box.left -= pad_w
        box.right += pad_w
        box.top -= pad_h*0.5
        box.bottom += pad_h

        has_chest = ('chest_top' in self.keypoints)
        has_hips = ('hip_l' in self.keypoints) and ('hip_r' in self.keypoints)
        #print(has_chest, has_hips)
        if has_chest and has_hips:
                x, y, _ = self.keypoints['chest_top']
                #x -= im_w/2.
                #y -= im_h/2.
                y1 = - ss*x + cs*y
                x, y = ((self.keypoints['hip_l'][0]+self.keypoints['hip_r'][0])/2., (self.keypoints['hip_l'][1]+self.keypoints['hip_r'][1])/2.)
                #x -= im_w/2.
                #y -= im_h/2.
                y2 = - ss*x + cs*y
                torso_len = y2-y1
                #print("Box", box.top, box.bottom, "y1", y1, "y2", y2, "torso", torso_len)
                box.top = min(box.top, y1 - 0.66*torso_len)
                box.bottom = max(box.bottom, y2 + 1.66*torso_len)
        else:
            if has_chest:
                x, y, _ = self.keypoints['chest_top']
                #x -= im_w/2.
                #y -= im_h/2.
                x_ = cs*x + ss*y
                y_ = - ss*x + cs*y
                box.top = min(box.top, y_-0.2*box.height)

            if has_hips:
                x, y = ((self.keypoints['hip_l'][0]+self.keypoints['hip_r'][0])/2., (self.keypoints['hip_l'][1]+self.keypoints['hip_r'][1])/2.)
                #x -= im_w/2.
                #y -= im_h/2.
                x_ = cs*x + ss*y
                y_ = - ss*x + cs*y
                box.bottom = max(box.bottom, box.top+2*(y_-box.top))

        cc = corners(box)
        cc2 = []
        for (x,y) in cc:
            x_ = cs*x - ss*y # + im_w/2.
            y_ = ss*x + cs*y # + im_h/2.
            cc2.append((x_, y_))

        #print("First pad:", box, cc2)

        def inbounds(p, w, h):
            return p[0]>=0 and p[1]>=0 and p[0]<w and p[1]<h

        top_inbounds = (not bounds_check) or inbounds(cc2[0], im_w, im_h) or inbounds(cc2[1], im_w, im_h)
        bottom_inbounds = (not bounds_check) or inbounds(cc2[2], im_w, im_h) or inbounds(cc2[3], im_w, im_h)

        pad_w = box.width * pad_factor
        pad_h = box.height * pad_factor

        #if (bottom_inbounds) and not any([x  in self.keypoints for x in ('ankle_l','ankle_r')]):
        #    box.bottom += pad_h
        #if (bottom_inbounds) and not any([x  in self.keypoints for x in ('ankle_l','ankle_r', 'knee_l', 'knee_r')]):
        #    box.bottom += pad_h
        if (top_inbounds) and not any([(x in self.keypoints) for k in ('ear_l', 'ear_r', 'nose_tip')]):
            box.top -= pad_h*0.5

        cc = corners(box)
        cc2 = []
        for (x,y) in cc:
            x_ = cs*x - ss*y # + im_w/2.
            y_ = ss*x + cs*y # + im_h/2.
            cc2.append((x_, y_))

        if debug:
            print("Second pad:", box, cc2)

        center = ((cc2[0][0]+cc2[3][0])/2., (cc2[0][1]+cc2[3][1])/2.)

        return center, self.tilt, box.width, box.height



def fix_brightness(image):
    ss = image[::4, ::4, :]
    #ss = ss.astype(np.float32)
    ss = ss.to(torch.float32)
    ss = (ss[:,:,0]+ss[:,:,1]+ss[:,:,2])/3.
    dynamic_range=(torch.min(ss), torch.max(ss))
    if dynamic_range[1]-dynamic_range[0]<16:
        return image

    ss = ss.reshape([-1])

    top10 = torch.topk(ss, int(0.10*ss.shape[0]), sorted=True)[0]
    p90 = top10[-1]
    p98 = top10[int(0.2*top10.shape[0])]

    #torch.sort(ss)
    #p98 = ss[int(0.98*ss.shape[0])]
    #p98 = np.percentile(ss,98)
    #p98 = torch.topk(ss, int(0.02*ss.shape[0]), sorted=True)[0][-1]

    #print(dynamic_range, p98)
    if p98 < 8:
        return image
    if p98 < 32: # underexposed
        dynamic_range = (dynamic_range[0], p98*2)
    else:
        if p90 < 128:
            dynamic_range = (dynamic_range[0], p90*2)


    #ref_image=np.copy(image)
    image = image.to(torch.float32)
    image = (image - dynamic_range[0]) / (dynamic_range[1] - dynamic_range[0])
    image = (torch.clamp(image, 0.0, 1.0)*255.).to(torch.uint8)
    return image

def outside(pt,box):
    return not (pt[0]>=box.left and pt[0]<=box.right and pt[1]>=box.top and pt[1]<=box.bottom)

def pt_inside(pt, box):
    return not outside(pt, box)

def inbounds_image(x, y, im):
    return x>=0 and y>=0 and x<im.shape[1] and y<im.shape[0]

# boxes are 'left, top, right, bottom')
def inside(box1, box2):
    cs = corners(box1) #[box1[0],box1[2],box1[1], box1[3]])
    return all([pt_inside(x, box2) for x in cs])

def estimate_blur_magnitude(image):
    np.set_printoptions(linewidth=300, edgeitems=100)
    if len(image.shape) == 3:
       image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    print(image.shape)
    tiled = np.tile(image, (3,3))
    tiled_blurred = cv.blur(cv.blur(tiled, (7,7)), (9,9))

    h0, w0 = image.shape
    h, w = tiled_blurred.shape 
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w)) - np.array([cy, cx])[:, None, None]
    weight = np.exp(-(x**2 + y**2).astype(float) / (w//8)**2)
    weight = weight[h0:2*h0, w0:2*w0]
    image = (image*weight + tiled_blurred[h0:2*h0, w0:2*w0]*(1-weight)).astype(np.uint8)

    #image = (tiled*weight + tiled_blurred*(1-weight)).astype(np.uint8)
    #image = (weight*255.).astype(np.uint8)
    #cv.imshow("Aligner",image)
    #cv.waitKey(-1)
    #image = image[h0:2*h0, w0:2*w0]


    # Compute the 2D Fourier Transform
    f = np.fft.fft2(image.astype(float) - np.mean(image))
    fshift = np.fft.fftshift(f)
    #print(image.shape)
    #print(fshift.shape, np.abs(fshift).min(), np.abs(fshift).max())
    #magnitude_spectrum = 20 * np.log(np.maximum(1.0, np.abs(fshift)))
    magnitude_spectrum = np.log(np.maximum(1.0, np.abs(fshift)))


    # Compute the radial profile (average magnitude vs. frequency)
    h, w = image.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w)) - np.array([cy, cx])[:, None, None]

    dynamic_range = 0.5*(magnitude_spectrum[cy+1,cx] + magnitude_spectrum[cy,cx+1])
    #noise = np.mean(magnitude_spectrum[-h//8:, -w//8:])

    #x_inv = np.maximum(-8, np.minimum(((w/2.) / (x + 0.01*np.where(x>0, 1, -1))).astype(int), 7))
    #x_inv = np.minimum(((h/2.) / (np.abs(y) + 0.01)).astype(int), 7)
    #y_inv = np.maximum(-8, np.minimum(((h/2.) / (y + 0.01*np.where(y>0, 1, -1))).astype(int), 7))

    #x_inv = 2.0 * np.log2(np.maximum(np.abs(x), 1.0))
    #y_inv = 2.0 * np.log2(np.maximum(np.abs(y), 1.0))

    #mask = (magnitude_spectrum > dynamic_range-4.0)

    for threshold in range(2,7):
        min_r = 128
        for phi in range(0, 180, 10):
            for r in range(1, 16):
                x = int(math.floor(0.5 + r * math.cos(math.radians(phi))))
                y = int(math.floor(0.5 + r * math.sin(math.radians(phi))))
                if x==0 and y==0:
                    continue
                if magnitude_spectrum[cy+y, cx+x] < dynamic_range-threshold:
                    min_r = min(min_r, r)
                    break
        print(threshold, min_r)
    """
    for ry in range(-32,32):
        if ry==0:
            continue
        if dynamic_range-np.max(magnitude_spectrum[cy+ry, cx+1:]) >= 5.0:
            continue
        for rx in range(1,32):
            level = dynamic_range-np.max(magnitude_spectrum[cy+ry, cx+rx:])
            if level>=5.0:
                r = math.sqrt((float(w)/rx)**2 + (float(h)/ry)**2)
                print(ry, rx, r)
                max_r = max(max_r, r)
                break
            #if not mask[cy+ry, cx+rx]:
    print(max_r)
    """
    return

    for ry in range(-32,32):
        s = ""
        for rx in range(32):
            level = int(dynamic_range-np.max(magnitude_spectrum[cy+ry, cx+rx:]))
            if level<0:
                level=0
            if level>9:
                level=9
            s += str(level)
            #bins = np.where(np.logical_and(x_inv==rx, y_inv==ry), 1, 0)
            #signal = (np.sum(bins*magnitude_spectrum)/np.sum(bins))/dynamic_range
            #print(rx, ry, signal)
            #if signal < noise+0.2:
            #    s += "-"
            #else:
            #    s += "+"
        print(s)

    return

    r = np.sqrt(x**2 + y**2)
    r = r.astype(int)

    r2 = (x_inv+8) + (y_inv+8)*16

    print(magnitude_spectrum)

    mean = np.sum(magnitude_spectrum) / (magnitude_spectrum.shape[0] * magnitude_spectrum.shape[1])

    bins = np.where(np.logical_and(x_inv==0, y_inv==0), 1, 0)
    noise = (np.sum(bins*magnitude_spectrum)/np.sum(bins))/mean

    for ry in range(-8,8):
        s = ""
        for rx in range(8):
            bins = np.where(np.logical_and(x_inv==rx, y_inv==ry), 1, 0)
            signal = (np.sum(bins*magnitude_spectrum)/np.sum(bins))/mean
            if signal < noise+0.2:
                s += "-"
            else:
                s += "+"
        print(s)

"""

noise_level = bin_profile.min() #[8,0]
dynamic_range = bin_profile.max()
noise_bins = (bin_profile < noise_level + (dynamic_range-noise_level)*0.2)

worst_signal = 0
for y in range(8):
    if y>0 and not noise_bins[y+8][8]:
        break
    for x in range(8):
        if y==0 and x==0:
            continue
        if x==7 or not noise_bins[y+8][x+8]:
            r = math.sqrt(x**2 + y**2)
            worst_signal = max(worst_signal, r)
            break

print(bin_profile)
print(noise_bins)
print(noise_level, dynamic_range, worst_signal)
# Compute mean magnitude per radius
radial_profile = np.bincount(r.ravel(), magnitude_spectrum.ravel()) / np.bincount(r.ravel())
radial_profile = radial_profile[:image.shape[0]//2]
noise_level = radial_profile[-1]
print(radial_profile / radial_profile.max())
# Estimate blur as the point where the power drops significantly
# (heuristic, may need tuning)
threshold = noise_level + (radial_profile.max() - noise_level) * 0.2
blur_radius = np.where(radial_profile < threshold)[0]
#print(blur_radius)
if len(blur_radius) > 0:
    print("blur", float(f.shape[0])/blur_radius[0])
    return float(f.shape[0])/blur_radius[0]
else:
   return 0
"""

# image: [H, W, 3] Torch uint8 GPU tensor
def run_detector(image, rot_range, detector, dev, annotate):
    min_permitted_size = [50,100]

    w = detector.inp_dim
    h = detector.inp_dim # 608,608

    canvas = torch.ones((2*rot_range, 3, detector.inp_dim, detector.inp_dim), dtype=torch.float32, device=dev) * 0.5

    img_w = image.shape[1]
    img_h = image.shape[0]

    assert img_w<=2*img_h and img_h<=2*img_w

    new_w = int(img_w * max(w / img_w, h / img_h))
    new_h = int(img_h * max(w / img_w, h / img_h))

    gpu_im2 = torch.flip(image.to(torch.float32), [-1]).permute(2,0,1).unsqueeze(0) / 255.0
    resized_image = torch.nn.functional.interpolate(gpu_im2, size=(new_h, new_w), mode='bilinear', antialias=True)
    resized_image = resized_image.clamp(min=0.0, max=1.0)

    scales_offsets = np.zeros([rot_range,6], dtype=np.float32)

    with torch.no_grad():
        for rot in range(rot_range):
            if rot==0:
                #im = image
                #gpu_im = gpu_im0
                rot_detector_input = resized_image
                rot_img_w = img_w
                rot_img_h = img_h
                #img_w = image.shape[1]
                #img_h = image.shape[0]
            else:
                rot_detector_input = torch.rot90(resized_image, rot, [2,3])
                #gpu_im = torch.rot90(gpu_im0, rot, [0,1])
                #im = np.copy(np.rot90(image, rot), order='C')
                if (rot & 1):
                    rot_img_w = img_h
                    rot_img_h = img_w
                else:
                    rot_img_w = img_w
                    rot_img_h = img_h
                #    img_h = image.shape[1]
                #    img_w = image.shape[0]
                #else:
                #    img_w = image.shape[1]
                #    img_h = image.shape[0]


            if rot_img_w > rot_img_h:
                scales_offsets[rot,:2] = [0, float(rot_img_w-rot_img_h)/rot_img_w] # dx
                scales_offsets[rot, 2:4] = [0,0] # dy
                scales_offsets[rot, 4] = float(rot_img_h)/rot_img_w # sx
                scales_offsets[rot, 5] = 1.0
                canvas[rot*2+0] = rot_detector_input[0, :, :, :w]
                canvas[rot*2+1] = rot_detector_input[0, :, :, -w:]
            else:
                scales_offsets[rot,:2] = [0,0]
                scales_offsets[rot,2:4] = [0, float(rot_img_h-rot_img_w)/rot_img_h  ]
                scales_offsets[rot,4] = 1
                scales_offsets[rot,5] = float(rot_img_w)/rot_img_h
                canvas[rot*2+0] = rot_detector_input[0, :, :h, :]
                canvas[rot*2+1] = rot_detector_input[0, :, -h:, :]

            #pp_img = canvas

        orig_dim_list = np.array([[w, w, w, w]]*canvas.shape[0], dtype=np.float32)
        orig_dim_list = torch.from_numpy(orig_dim_list)
        det_result = detector.images_detection(canvas, orig_dim_list)

    if isinstance(det_result, int):
        return []

    det_result = det_result.cpu().numpy()

    detections = []

    if annotate:
        disp = (canvas*255.).cpu().numpy().astype(np.uint8).transpose([0,2,3,1])[:,:,:,::-1]
        if rot_range==4:
            disp1 = disp[:rot_range]
            disp2 = disp[rot_range:]
            disp1 = disp1.transpose([1,0,2,3]).reshape([h, rot_range*w, 3])
            disp2 = disp2.transpose([1,0,2,3]).reshape([h, rot_range*w, 3])
            disp = np.concatenate([disp1, disp2], axis=0)
        else:
            disp = np.concatenate([disp[0],disp[1]], axis=1)
            disp = np.copy(disp, order='C')

    tot_detections = 0

    for rot in range(rot_range):
        if annotate:
            print("rot", rot)
        if False:
            disp_v2 = image.cpu().numpy()
            if rot != 0:
                disp_v2 = np.copy(np.rot90(disp_v2, rot), order='C')
        if rot & 1:
            img_h = image.shape[1]
            img_w = image.shape[0]
        else:
            img_w = image.shape[1]
            img_h = image.shape[0]
        v = []

        discard_count = [0,0]

        for d in det_result:
            if int(d[0])//2 != rot:
                continue
            half = int(d[0]) % 2
            if d[5]<0.5:
                continue
            dx = scales_offsets[rot, half]
            dy = scales_offsets[rot, half+2]
            sx = scales_offsets[rot, 4]
            sy = scales_offsets[rot, 5]

            box0 = Box(left=img_w*scales_offsets[rot, 0], top=img_h*scales_offsets[rot, 2], right=img_w*(scales_offsets[rot, 0]+sx), bottom=img_h*(scales_offsets[rot, 2]+sy))
            box1 = Box(left=img_w*scales_offsets[rot, 1], top=img_h*scales_offsets[rot, 3], right=img_w*(scales_offsets[rot, 1]+sx), bottom=img_h*(scales_offsets[rot, 3]+sy))
            #print(d)
            box = Box(left=img_w*(d[1]*sx/w + dx), top=img_h*(d[2]*sy/w + dy), right=img_w*(d[3]*sx/w + dx), bottom=img_h*(d[4]*sy/w + dy))
            #print(rot, d, box)
            #box.discard = d[5]

            bw = box.width
            bh = box.height
            if bw<=min_permitted_size[0] or bh<=min_permitted_size[1]:
                continue

            #if annotate:
            #    print(box, box0, box1)

            #print(half, box)

            # We now have a bunch of detections corresponding to two different views into the image.
            # Some of these detections are actually the same person. We need to filter.

            # Discount any detection from the second view that is completely within the first view.

            discard = False
            if half==1 and inside(box, box0):

                discard = True
                discard_count[0] += 1
                #continue
            # Discount any detection from the first view that is inside the second view and ends on the border of the view.
            elif half==0 and inside(box, box1):
                if ((img_w > img_h) and (d[3]>w-2)) or ((img_h > img_w) and (d[4]>w-2)):
                    discard = True
                    discard_count[1] += 1
            #print("Drawing box", drawing_box, "discard", discard)
            if annotate:
                if rot_range==4:
                    draw_dx = ((rot*2+half) % 4) * w
                    draw_dy = ((rot*2+half) // 4) * w
                else:
                    draw_dx = half*w
                    draw_dy = 0
                drawing_box = Box(left=draw_dx + d[1], right=draw_dx+d[3], top=draw_dy+d[2], bottom=draw_dy+d[4])
                draw_bounding_box(disp, drawing_box, color=(0,0,0) if discard else (64,0,0), w=2)
            box.discard = discard
            v.append(box)
        if annotate:
            print(rot, len(v), "detections, ", discard_count[0], " + ", discard_count[1], "dropped")
        """
        for box in v:
            discard = box.discard
            draw_bounding_box(disp_v2, box, color=(0,0,0) if discard else (64,0,0), w=4)

        cv.imshow("Aligner", cv.resize(disp_v2, (disp_v2.shape[1]//4, disp_v2.shape[0]//4)))
        c=cv.waitKey(-1)
        if c==27:
            exit(0)
        """
        v = [box for box in v if not box.discard]
        detections.append(v)
        tot_detections += len(v)

    if annotate and tot_detections > 0:
        cv.imshow("Aligner", disp) # cv.resize(disp, (disp.shape[1]//2, disp.shape[0]//2)))
        c=cv.waitKey(-1)
        if c==27:
            exit(0)
    #print(detections)
    return detections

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

def rotate_box(box, w, h, rot, mode=0):
    if rot==0:
        return box
    top = box.top
    left = box.left
    bottom = box.bottom
    right = box.right
    if mode==0:
        if rot==1:
            return Box(left=w-bottom, top=left, right=w-top, bottom=right)
        elif rot==2:
            return Box(left=w-right, top=h-bottom, right=w-left, bottom=h-top)
        else:
            return Box(left=top, top=h-right, right=bottom, bottom=h-left)
    else:
        if rot==1:
            return Box(left=h-bottom, top=left, right=h-top, bottom=right)
        elif rot==2:
            return Box(left=w-right, top=h-bottom, right=w-left, bottom=h-top)
        else:
            return Box(left=top, top=w-right, right=bottom, bottom=w-left)


def autotag_alphapose(solver, **kwargs):
    return solver.autotag(**kwargs)

#def extend_alphapose(solver, **kwargs):
#    return solver.extend(**kwargs)

class AlphaposeSolver:
    def __init__(self):
        dev = torch.device("cuda:0")
        print(os.getpid(), dev)
        cfg = update_config("../AlphaPose/256x192_res50_lr1e-3_2x-dcn-combined.yaml")

        args = argparse.Namespace(cfg='256x192_res50_lr1e-3_2x-dcn-combined.yaml', checkpoint='./multi_domain_fast50_dcn_combined_256x192.pth', sp=False, detector='yolo', detfile='', inputpath='', inputlist='', inputimg='', outputpath='.', 
            save_img=False, vis=True, showbox=False, profile=False, format=None, min_box_area=0, detbatch=1, posebatch=64, eval=False, gpus=[0], qsize=1024, flip=False, debug=False, webcam=-1, save_video=False, vis_fast=False, pose_flow=False, 
            pose_track=False, device=dev)

        cfg.CONFIG='../AlphaPose/detector/yolo/cfg/yolov3-spp.cfg'
        cfg.WEIGHTS='../AlphaPose/detector/yolo/data/yolov3-spp.weights'
        #print(cfg.get('CONFIG'))
        self.detector = YOLODetector(cfg, args)
        #det_loader = DetectionLoader(input_source, YOLODetector(cfg, args), cfg, args, batchSize=args.detbatch, mode=mode, queueSize=args.qsize)
        #det_worker = det_loader.start()

        self.pose_model = builder.build_sppe(cfg.MODEL, preset_cfg=cfg.DATA_PRESET)
        self.pose_model.load_state_dict(torch.load("../AlphaPose/multi_domain_fast50_dcn_combined_256x192.pth", map_location=dev))
        self.pose_model.eval()
        self.pose_model.to(dev)

        #data_len = det_loader.length
        self.heatmap_to_coord = get_func_heatmap_to_coord(cfg)
        self.eval_joints = [*range(0,136)]
        self.norm_type = cfg.LOSS.get('NORM_TYPE', None)
        self.hm_size = cfg.DATA_PRESET.HEATMAP_SIZE

        #_input_size = cfg.DATA_PRESET.IMAGE_SIZE
        #_output_size = cfg.DATA_PRESET.HEATMAP_SIZE
        #_sigma = cfg.DATA_PRESET.SIGMA
        #print(_input_size, _output_size, _sigma)

        #print(cfg.DATA_PRESET.TYPE)
        #if cfg.DATA_PRESET.TYPE == 'simple':
        #pose_dataset = builder.retrieve_dataset(cfg.DATASET.TRAIN)
        #transformation = SimpleTransform(
        #    pose_dataset, scale_factor=0,
        #    input_size=_input_size,
        #    output_size=_output_size,
        #    rot=0, sigma=_sigma,
        #    train=False, add_dpg=False, gpu_device=dev)

        self.dev = dev

        self.min_head = 50
        self.min_reported_face = 30
        self.min_reported_torso = 200

    def get_head_box(self, pose_score, pose_coord, scale, annotate):
        head_ids = [0,1,2,3,4] + list(range(26,94))
        head_points = []

        for k in head_ids:
            x,y = pose_coord[k]
            if pose_score[k] < 0.1:
               continue
            #if outside((x,y), box):
            #   continue
            head_points.append((x,y))

        if len(head_points) == 0:
            if annotate:
                print("Rejected (no head)")
            return None, None

        head_box = bounding_box(head_points)

        if False: # disabled until I get scale right
            if len(head_points) >= 8:
                if head_box.width*scale<self.min_head and head_box.height*scale<self.min_head:
                    if annotate:
                        print("Rejected head (too small)")
                    return None, None
        #if head_box.height > 0.25*box.height:
        #    # detected face is more than a quarter of the total bounding box.
        #    # Considering that head_box is commonly at most half of the actual face 
        #    # (we have no keypoints above the brows, and the few keypoints on the chin are usually weak),
        #    # if it is _that_ large, it probably means that there's no body in the picture at all,
        #    # or it cuts off just below the shoulders.
        #    if annotate:
        #        print("Rejected head (too large)")
        #    return None, None
        return head_box, head_points

    #
    #  This is called in one of two contexts.
    #
    #  1. 'transform' is None; 'rot' is an int (0-3); 'box' and 'cropped_box' are bounding boxes in the image ('cropped_box' is a misnomer, it's really _padded_ box, padded to the correct AR)
    #
    #  2. 'transform' is a 2x3 matrix, 'rot'/'box'/'cropped_box' are all None.
    #
    #  In both cases, we produce:
    #    ch.body_box, ch.head_box, ch.keypoints: in the original image (*NOT* in the rotated image)
    #  
    #    ch.view_keypoints: in the transformed image (in case 1, translated and rotated by a multiple of 90 degrees; in case 2, translated and rotated by a free angle)
    #
     #  'Bounding boxes are tricky. Both cases must be handled carefully.
    # 
    def construct_character(self, pose_coord, pose_score, box, image, annotate, transform=None, rot=None, gpu_im = None, frame_num = 0):
        #face_hand_num = 110
        #print(preds.shape)
        # preds.shape is [136,64,48]
        #pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord_simple(preds[self.eval_joints[:-face_hand_num]], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)
        #pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord_simple_regress(preds[self.eval_joints[-face_hand_num:]], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)

        #pose_coord = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
        #pose_score = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)

        #pose_coords_body_foot, pose_scores_body_foot = self.heatmap_to_coord[0](
        #    preds[j, self.eval_joints[:-face_hand_num]], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)
        #pose_coords_face_hand, pose_scores_face_hand = self.heatmap_to_coord[1](
        #    preds[j, self.eval_joints[-face_hand_num:]], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)
        debug = False
        bound = [image.shape[1], image.shape[0]]
        if (rot is not None) and (rot & 1):
            bound = [bound[1], bound[0]]

        #if cropped_box is None:
        #    cropped_box = Box(left=0, top=0, right=192, bottom=256)

        if transform is None:
            scale = 1.0
        else:
            scale = math.sqrt(transform[0][0]**2 + transform[0][1]**2) #  TODO: or 1/... ?

        if pose_score[0]>0.1 and pose_score[19]>0.1: # 0 is nose_tip and 19 is hip_center
            dx = pose_coord[0][0] - pose_coord[19][0]
            dy = pose_coord[0][1] - pose_coord[19][1]
        elif pose_score[18]>0.1 and pose_score[19]>0.1: # 18 is chest_top
            dx = pose_coord[18][0] - pose_coord[19][0]
            dy = pose_coord[18][1] - pose_coord[19][1]
        elif pose_score[0]<0.1 and pose_score[18]<0.1 and pose_score[19]>0.1 and pose_score[15]>0.1: # ankle_l
            dx = pose_coord[19][0] - pose_coord[15][0]
            dy = pose_coord[19][1] - pose_coord[15][1]
        else:
            dx = 0
            dy = 0

        if dy>0.001: # picture is upside down
            if annotate:
                print("nose_tip", pose_coord[0], "chest_top", pose_coord[18],"hip_center", pose_coord[19])
                print("Skip (upside down)")
            return None

        head_box, head_points = self.get_head_box(pose_score, pose_coord, scale, annotate)

        if head_box is None:
            return None

        #if box is not None:
        #    box.to_int()
        #head_box.to_int()
        if annotate:
            print("Head:", head_box)

        max_face = 0.0

        keypoints = {}
        for k in alphapose_ids:
            if isinstance(k, int):
                if k>=26:
                    max_face = max(max_face, pose_score[k])
                threshold = 0.2 if k<34 else 0.1
                x,y = pose_coord[k]
                if annotate:
                    print(alphapose_ids[k], x, y, pose_score[k])
                if pose_score[k]<threshold:
                    continue
                mean_pose_score = pose_score[k]
            else:
                threshold = 0.2 if k[0]<34 else 0.1
                x = np.mean([pose_coord[kk][0] for kk in k])
                y = np.mean([pose_coord[kk][1] for kk in k])
                mean_pose_score = np.mean([pose_score[kk] for kk in k])
                if annotate:
                    print(alphapose_ids[k], x, y, mean_pose_score)
                if any([pose_score[kk]<threshold for kk in k]):
                    continue

            if x<0 or y<0 or x>=bound[0] or y>=bound[1]: # Inferred keypoints beyond the scope of the original image
                continue

            if box is not None:
                if x<box.left or y<box.top or x>box.right or y>box.bottom:
                    continue

            keypoints[alphapose_ids[k]] = (x, y, mean_pose_score)

        # if there are no high- or even medium-confidence detailed facial detections, assume that nothing except possibly ears is visible
        if max_face < 0.1:
            if debug:
                print("Face not visible")
            for k in ("nose_tip_rough", "eye_l", "eye_r"):
                if k in keypoints:
                    del keypoints[k]

        if (rot is not None) and rot!=0 and (box is not None):
            #print(rot, "w", image.shape[1], "h", image.shape[0])
            box_ = rotate_box(box, image.shape[1], image.shape[0], rot, mode=0)
            if debug:
                print("Rotating the initial bounding box from", box, "to", box_)
            box = box_


        if len(keypoints) == 0:
            return None

        ch = character_view()


        """
        if box is not None:
            #ch.body_box=rotate_box(box, image.shape[1], image.shape[0], rot)
            ch.body_box.left = max(ch.body_box.left, 0)
            ch.body_box.top = max(ch.body_box.top, 0)
            ch.body_box.right = min(ch.body_box.right, bound[0])
            ch.body_box.bottom = min(ch.body_box.bottom, bound[1])
        else:
            ch.body_box = None
        """
        #box = ch.body_box
        #head_box = ch.head_box
        #ch.body_box = box
        #ch.head_box = head_box

        ch.face_size = -1
        ch.view = None
        ch.keypoints = {}
        ch.id = -1
        ch.rot = 0 #rot if (rot is not None) else 0
        ch.head_leg_ratio = -1
        ch.head_torso_ratio = -1
        ch.head_body_ratio = -1
        ch.kid_score = 0

        ch.valid = True

        #if box is not None:
        #    pad = max(50, max(int(0.2*box.width), int(0.1*box.height)))

        for k in keypoints:
            x, y, wt = keypoints[k]
            if transform is None:
                x, y = rot90(x, y, image.shape[1], image.shape[0], rot, mode=1)#(4-rot) % 4)
                if debug:
                    print(k, "global coords", int(x), int(y), wt)
            else:
                x_ = transform[0][0]*x + transform[0][1]*y + transform[0][2]
                y_ = transform[1][0]*x + transform[1][1]*y + transform[1][2]
                x,y = x_,y_
                #if annotate:
                if debug:
                    print(k, "global coords", int(x), int(y), wt)
            if x<0 or y<0 or x>=image.shape[1] or y>=image.shape[0]:
                continue
            ch.keypoints[k] = (int(x),int(y), wt)
            """
            if transform is None:
                if (box is not None): # and (rot is not None):
                    #x,y = rot90(x, y, image.shape[1], image.shape[0], (4-rot) % 4)
                    if outside((x,y), box):
                        continue
                #if x<0 or y<0 or x>=bound[0] or y>=bound[1]:
                #    continue
                ch.keypoints[k] = (int(x),int(y), wt)
                if ch.body_box is not None:
                    ch.body_box.top = min(ch.body_box.top, max(y-pad, 0))
                    ch.body_box.left = min(ch.body_box.left, max(x-pad, 0))
                    ch.body_box.bottom = max(ch.body_box.bottom, min(y+pad, bound[0]))
                    ch.body_box.right = max(ch.body_box.right, min(x+pad, bound[1]))
            """

        if len(ch.keypoints) == 0:
            return None

        head_box = rotate_box(head_box, image.shape[1], image.shape[0], rot, mode=1)

        ch.has_face = len(head_points)>=8
        ch.has_legs = ('ankle_l' in ch.keypoints) and ('ankle_r' in ch.keypoints)

        principals = ['nose_tip', 'shoulder_l', 'shoulder_r', 'ear_l', 'ear_r', 'chest_top', 'hip_l', 'hip_r']
        nprincipals = sum([x in ch.keypoints for x in principals])

        if nprincipals < 4:
            if annotate:
                print("Rejecting (only %d principal points)" % nprincipals)

        if not (ch.has_face or ch.has_legs):
            if annotate:
                print("Rejecting (no face or legs)")

        #if box is None:
        #    assert transform is not None
        #    box = bounding_box(ch.keypoints.values())
        #    global_head_points = []
        #    for x_,y_ in head_points:
        #        x_ = transform[0][0]*x + transform[0][1]*y + transform[0][2]
        #        y_ = transform[1][0]*x + transform[1][1]*y + transform[1][2]
        #        global_head_points.append((x_, y_))
        #    head_box = bounding_box(global_head_points)
        #else:
        #    assert rot is not None
        #    if rot!=0:
        #        box = rotate_box(box, image.shape[1], image.shape[0], rot)
        #        #cropped_box = rotate_box(cropped_box, image.shape[1], image.shape[0], rot)
        #        head_box = rotate_box(head_box, image.shape[1], image.shape[0], rot)

        ch.body_box = box
        ch.head_box = head_box
        #TODO: possibly do another run through the model, feeding only the face (maybe we'll get better-accuracy coordinates?)

        if annotate:
            print("Found a character at", ch.body_box) #, "(", len(found_chars), "chars found so far in this frame)")
        """
        if annotate:
            print(ch.body_box, ch.head_box)
            print(rotated_image.shape)
            disp = np.copy(rotated_image, order='C')
            draw_bounding_box(disp, ch.body_box)
            draw_bounding_box(disp, ch.head_box)
            cv.imshow("Aligner", cv.resize(disp, (disp.shape[1]//2, disp.shape[0]//2)))
            cv.waitKey(-1)
        """

        if annotate:
            #print(j, "body", ch.body_box, "head", ch.head_box)
            print("eye_outer weights:", pose_score[62], pose_score[71])
            print("eye weights:", pose_score[1], pose_score[2])
            #print("Head points:", len(head_points))

        #if ch.body_box is None:
        #    ch.view_keypoints = {}
        #    for kp in ch.keypoints:
        #        x, y, s = ch.keypoints[kp]
        #        ch.view_keypoints[kp] = (int(x), int(y), s)
        #        x_ = transform[0][0]*x + transform[0][1]*y + transform[0][2]
        #        y_ = transform[1][0]*x + transform[1][1]*y + transform[1][2]
        #        ch.keypoints[kp] = (int(x_), int(y_), s)

        ch.valid = (nprincipals >= 4) and (ch.has_face or ch.has_legs)

        if ch.valid:
            ch = self.face_refine(gpu_im, ch, frame_num)

        if not ch.compute_ratios(annotate):
            if annotate:
                print("compute_ratios fail")
        elif ch.face_size >= 0.2*min(image.shape[0], image.shape[1]):
            if annotate:
                print("Rejecting (too large)")
            ch.valid = False
        if annotate:
            print("Face scale %.4f, ratios %.4f %.4f %.4f" % (ch.face_size, ch.head_leg_ratio, ch.head_torso_ratio, ch.head_body_ratio))

        if ch.body_box is None and len(ch.keypoints) > 0:
            ch.body_box = bounding_box(ch.keypoints.values())


        ch.body_box.to_int()
        ch.head_box.to_int()
        ch.body_box.left = max(ch.body_box.left, 0)
        ch.body_box.top = max(ch.body_box.top, 0)
        ch.body_box.right = min(ch.body_box.right, image.shape[1])
        ch.body_box.bottom = min(ch.body_box.bottom, image.shape[0])
        ch.head_box.left = max(ch.head_box.left, 0)
        ch.head_box.top = max(ch.head_box.top, 0)
        ch.head_box.right = min(ch.head_box.right, image.shape[1])
        ch.head_box.bottom = min(ch.head_box.bottom, image.shape[0])
        if debug:
            print("Body box:", ch.body_box)
        ch.view_keypoints = {}
        for kp in ch.keypoints:
            if transform is None:
                x, y, s = ch.keypoints[kp]
                x, y = int(x-ch.body_box.left), int(y-ch.body_box.top)
                #x, y = rot90(x, y, ch.body_box.width, ch.body_box.height, (4-rot)%4) # TODO: sign
                x, y = rot90(x, y, ch.body_box.width, ch.body_box.height, (4-rot)%4, mode=0)
                ch.view_keypoints[kp] = (x, y, s)
            else:
                x, y, s = ch.keypoints[kp]
                #x_ = transform[0][0]*x + transform[0][1]*y + transform[0][2]
                #y_ = transform[1][0]*x + transform[1][1]*y + transform[1][2]

                D = transform[0][0]*transform[1][1]-transform[1][0]*transform[0][1]
                x -= transform[0][2]
                y -= transform[1][2]
                x_ = (transform[1][1]*x + transform[1][0]*y) / D
                y_ = (transform[0][1]*x + transform[0][0]*y) / D
                #if kp in keypoints:
                #    print("###")
                #    print(x_, y_, keypoints[kp][0], keypoints[kp][1])
                #    print("###")
                x = x_
                y = y_

                #print(kp, ch.keypoints[kp])
                ch.view_keypoints[kp] = (int(x*scale), int(y*scale), s)

        return ch
    
    def extend(self, vc, findings, last_frame, first_frame, char=None):
        print("first_frame", first_frame, "last_frame", last_frame, "char", char)
        annotate = False
        debug = False
        dev = self.dev
        lend = int(vc.get(cv.CAP_PROP_FRAME_COUNT))
        read_error_count = 0
        last_frame = min(last_frame, lend)

        image_prev = None

        chars = list(findings.keys())
        chars = [x for x in chars if isinstance(x, int) and x>=0]
        if char is not None:
            if not (char in chars):
                print("ERROR: unknown character id")
                print(char)
                print(chars)
                return
            chars = [char]

        virt_mem = psutil.virtual_memory().total
        w = int(vc.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(vc.get(cv.CAP_PROP_FRAME_HEIGHT))
        req_mem = (last_frame-first_frame)*w*h*3
        two_way = True
        if req_mem > virt_mem:
            print("Required memory exceeds available system memory, doing one-way extension")
            two_way = False

        # Sort characters by frame number.
        has_torso = 0
        total = 0
        find_counts={}
        for c in chars:
            v = findings[c]
            t = []
            for i,view in enumerate(v):
                if hasattr(view, 'torso_scale'):
                    has_torso += 1
                else:
                    findings[c][i].torso_scale = -1
                total += 1
                t.append((view.frame_num, i))
            frame_nums = [x[0] for x in t]
            if len(frame_nums) != len(set(frame_nums)):
                print("ERROR: duplicate frame numbers in track", c)
                return findings
            age_tag = getattr(t[0], "age", None)
            t.sort()
            v = [v[i] for _,i in t]
            if age_tag is not None:
                v[0].age = age_tag
            findings[c] = v

        #print(has_torso, "/", total, "with torso scale")
        """
        if play_direction==1:
            frame_num = -1
        else:
            frame_num = lend-1
            if frame_num > 2400-1:
                frame_num = 2400-1
        """
        frames = []
        frame_num = -1

        if two_way:
            while True:
                if annotate or not (frame_num % 100):
                    print(frame_num)
                #t1 = time.time()
                ret, image = vc.read()
                frame_num += 1 
                if not ret:
                    if frame_num < lend:
                        print("ERROR: failed to read", name, "at frame", frame_num, "/", lend)
                    if read_error_count >= 5:
                        break
                    read_error_count += 1
                    continue
                if frame_num >= last_frame:
                    break
                if frame_num < first_frame:
                    frames.append(None)
                else:
                    frames.append(image)
            print("read", frame_num, "frames")

        directions = (1,-1) if two_way else (1,)

        for play_direction in directions:
            # Run forward and try to fill any gaps.
            if two_way:
                if play_direction==1:
                    image_prev = frames[0]
                    frame_num = first_frame+1
                else:
                    frame_num = min(last_frame-1, int(lend-1))
                    image_prev = frames[frame_num]
                    frame_num -= 1
            else:
                ret, image_prev = vc.read()
                frame_num = 1

            with torch.no_grad():
                while True:
                    if annotate or not (frame_num % 100):
                        print(frame_num)

                    if two_way:
                        image = frames[frame_num]
                    else:
                        ret, image = vc.read()
                        if not ret:
                            if frame_num < lend:
                                print("ERROR: failed to read", name, "at frame", frame_num, "/", lend)
                            break
                        if frame_num < first_frame:
                            image_prev = image
                            frame_num += 1
                            continue

                    #t1 = time.time()
                    """
                    if play_direction==-1:
                        if frame_num < 0:
                            break
                        vc.set(cv.CAP_PROP_POS_FRAMES, frame_num)
                        ret, image = vc.read()
                        frame_num -= 1
                    else:
                        ret, image = vc.read()
                        frame_num += 1 
                        if not ret:
                            if frame_num < lend:
                                print("ERROR: failed to read", name, "at frame", frame_num, "/", lend)
                            if read_error_count >= 5:
                                break
                            read_error_count += 1
                            continue
                        if frame_num >= 2400:
                            break
                    """
                    #debug=(frame_num==2422)
                    #if play_direction == -1:
                    gaps = []
                    if play_direction == 1:
                        for c in chars:
                            for i, v in enumerate(findings[c]):
                                if debug:
                                    print(c, i, v, v.frame_num == frame_num-1, i==len(findings[c])-1)
                                if v.frame_num == frame_num-1:
                                    if i==len(findings[c])-1 or findings[c][i+1].frame_num > frame_num:
                                        gaps.append((c, i))
                    else:
                        for c in chars:
                            for i, v in enumerate(findings[c]):
                                if v.frame_num == frame_num+1:
                                    if i==0 or findings[c][i-1].frame_num < frame_num:
                                        gaps.append((c, i))

                    images = [image_prev, image]
                    if len(gaps)>0:
                        print(len(gaps), "possible characters in", frame_num)
                        H = estimate_mean_displacement(images[0], images[1])
                        if H is not None:
                            xf_images = torch.zeros((len(gaps), 3, 256, 192), dtype=torch.float32, device=dev)

                            gpu_im0 = torch.from_numpy(images[1]).to(dev)
                            gpu_im0 = fix_brightness(gpu_im0)

                            gpu_im_prev0 = torch.from_numpy(images[0]).to(dev)
                            gpu_im_prev0 = fix_brightness(gpu_im_prev0)

                            model_input = []

                            for j, (c, i) in enumerate(gaps):
                                if debug:
                                    print("Frame", frame_num, "character", c)
                                last_char = copy.deepcopy(findings[c][i])
                                #print("Character id",last_char.id, "at known frame", last_char.frame_num, "rot", last_char.rot)
                                last_char.global_motion(H, debug=debug)
                                last_char.straighten(None, annotate=debug)
                                center, tilt, box_width, box_height = last_char.predict_location(image.shape[1], image.shape[0], debug=debug)
                                if debug:
                                    print(center, tilt, box_width, box_height)
                                model_input.append((center, tilt, box_width, box_height))
                            pose_coords, pose_scores, transforms, full_sizes, scales, tilts, full_scale_transforms, _ = self.run_model_extended(gpu_im0, model_input, frame_num, debug=debug)


                            for j in range(len(gaps)):
                                ch = self.construct_character(pose_coords[j], pose_scores[j], box=None, image=image, annotate=debug, transform=transforms[j], gpu_im = gpu_im0, frame_num = frame_num)
                                if (ch is None) or (not ch.valid):
                                    if debug:
                                        print("Skipping character", j, "in frame", frame_num, "(failed to construct)")
                                    continue

                                dup = None
                                for c in chars:
                                    if c==-1:
                                        continue
                                    for i, v in enumerate(findings[c]):
                                        if v.frame_num == frame_num:
                                            if ch.match(v, tol=0.5, annotate=False):
                                                dup = (c, i)
                                if dup is not None:
                                    if debug:
                                        print("Skipping character", j, "in frame", frame_num, "(duplicate of track", dup[0], ")")
                                    continue

                                ch.tilt = tilts[j]
                                #scale = scales[j]
                                full_size = (int(full_sizes[j][0]), int(full_sizes[j][1]))
                                ch.view = gpu_warp_affine(gpu_im0, full_scale_transforms[j], full_size, bilinear=True, alpha=False)

                                ch.straighten(gpu_im0, annotate=False)
                                ch.body_box = Box(0, 0, 0, 0)
                                ch.head_box = Box(0, 0, 0, 0)

                                track = gaps[j][0]
                                gap_pos = gaps[j][1]

                                ch.id = findings[track][0].id
                                ch.frame_num = frame_num

                                print("Inserting character in track", track, "at position", gap_pos, "frame_num", ch.frame_num)
                                if not (track in find_counts):
                                    find_counts[track] = [frame_num]
                                else:
                                    find_counts[track].append(frame_num)
                                if play_direction==-1:
                                    if gap_pos==0 and hasattr(findings[track][0], 'age'):
                                        ch.age = findings[track][0].age
                                    findings[track] = findings[track][:gap_pos] + [ch] + findings[track][gap_pos:]
                                    #if gap_pos>1:
                                    #    print(gap_pos-1, findings[track][gap_pos-1].frame_num)
                                    #print(gap_pos, findings[track][gap_pos].frame_num)
                                    #if gap_pos+1<len(findings[track]):
                                    #    print(gap_pos+1, findings[track][gap_pos+1].frame_num)
                                else:
                                    findings[track] = findings[track][:gap_pos+1] + [ch] + findings[track][gap_pos+1:]
                                    #if gap_pos>1:
                                    #    print(gap_pos-1, findings[track][gap_pos-1].frame_num)
                                    #print(gap_pos, findings[track][gap_pos].frame_num)
                                    #if gap_pos+1<len(findings[track]):
                                    #    print(gap_pos+1, findings[track][gap_pos+1].frame_num)
                                    #if gap_pos+2<len(findings[track]):
                                    #    print(gap_pos+2, findings[track][gap_pos+2].frame_num)
                    image_prev = image
                    if play_direction==-1:
                        frame_num -= 1
                        if frame_num < first_frame:
                            break
                    else:
                        frame_num += 1 
                        if frame_num >= len(frames):
                            break

        for k in find_counts:
            find_counts[k].sort()
            print(k, "added", len(find_counts[k]), "observations", ":", find_counts[k])
        return findings

    def run_model_extended(self, gpu_im, boxes, frame_num, debug=False, get_raw_preds=False):
        dev = self.dev
        xf_images = torch.zeros((len(boxes), 3, 256, 192), dtype=torch.float32, device=dev)
        padded_boxes = []
        transforms = []
        full_sizes = []
        scales = []
        tilts = []
        full_scale_transforms = []
        raw_preds = None
        for j in range(len(boxes)):
            center, tilt, box_width, box_height = boxes[j]
            #print(boxes[j])
            xf_images, new_transform, full_size, scale, full_scale_transform = gpu_transform_general(xf_images, j, gpu_im, center, tilt, box_width, box_height)
            transforms.append(new_transform)
            full_sizes.append(full_size)
            scales.append(scale)
            tilts.append(tilt)
            full_scale_transforms.append(full_scale_transform)

            if debug: #frame_num>=275:
                img = xf_images[j].clone()
                img[0].add_(0.406)
                img[1].add_(0.457)
                img[2].add_(0.480)
                img = (img*255.).to(torch.uint8).permute(1,2,0)
                img = img.cpu().numpy().astype(np.uint8)[:,:,::-1]
                print("Showing view at the expected location")
                cv.imshow("Aligner", cv.resize(img, [img.shape[1]*2, img.shape[0]*2]))
                if cv.waitKey(-1)==27:
                    exit(0)


        preds = self.pose_model(xf_images)

        pose_coord = np.zeros([len(boxes), 136, 2], dtype=np.float32)
        pose_score = np.zeros([len(boxes), 136, 1], dtype=np.float32)
        for j in range(len(boxes)):
            pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord_simple(preds[j,:26], (0, 0, 192, 256), hm_shape=self.hm_size, norm_type=self.norm_type)
            pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord_simple_regress(preds[j,26:], (0, 0, 192, 256), hm_shape=self.hm_size, norm_type=self.norm_type)

            pose_coord[j] = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
            pose_score[j] = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)

        rv = [pose_coord, pose_score, transforms, full_sizes, scales, tilts, full_scale_transforms, xf_images]
        if get_raw_preds:
            rv.append(preds)
        return rv

    def run_model_direct(self, cpu_im):

        assert cpu_im.shape[0]==256
        assert cpu_im.shape[1]==192

        img = torch.tensor(cpu_im).to(self.dev).to(torch.float32).permute(2,0,1)/256.

        img[0].add_(-0.406)
        img[1].add_(-0.457)
        img[2].add_(-0.480)

        img = img.reshape([1,3,256,192])

        preds = self.pose_model(img)

        pose_coord = np.zeros([136, 2], dtype=np.float32)
        pose_score = np.zeros([136, 1], dtype=np.float32)

        pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord_simple(preds[0,:26], (0, 0, 192, 256), hm_shape=self.hm_size, norm_type=self.norm_type)
        pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord_simple_regress(preds[0,26:], (0, 0, 192, 256), hm_shape=self.hm_size, norm_type=self.norm_type)

        pose_coord = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
        pose_score = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)

        return pose_coord, pose_score

    def run_model_simple(self, gpu_im, boxes, frame_num):
        xf_images = torch.zeros((len(boxes), 3, 256, 192), dtype=torch.float32, device=self.dev)
        padded_boxes = []
        for j in range(len(boxes)):
            box = boxes[j]
            #print("Initial box", box)
            xf_images, padded_box = gpu_transform(xf_images, j, gpu_im, box, flip_rgb=True, extend=True)
            #print("Padded box", j, ":", padded_box)
            padded_boxes.append(padded_box)

            if False: #frame_num>=285:
                img = xf_images[j].clone()
                img[0].add_(0.406)
                img[1].add_(0.457)
                img[2].add_(0.480)
                img = (img*255.).to(torch.uint8).permute(1,2,0)
                img = img.cpu().numpy().astype(np.uint8)[:,:,::-1]
                print("Showing view at the expected location")
                cv.imshow("Aligner", cv.resize(img, [img.shape[1]*2, img.shape[0]*2]))
                if cv.waitKey(-1)==27:
                    exit(0)


        preds = self.pose_model(xf_images)

        pose_coord = np.zeros([len(boxes), 136, 2], dtype=np.float32)
        pose_score = np.zeros([len(boxes), 136, 1], dtype=np.float32)
        for j in range(len(boxes)):
            padded_box = padded_boxes[j]
            pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord_simple(preds[j,:26], (padded_box.left, padded_box.top, padded_box.right, padded_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)
            pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord_simple_regress(preds[j,26:], (padded_box.left, padded_box.top, padded_box.right, padded_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)

            pose_coord[j] = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
            pose_score[j] = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)

        return pose_coord, pose_score

    #def face_refine

    def face_refine(self, gpu_im, ch, frame_num, debug=False):
        debug = False
        if not 'nose_tip' in ch.keypoints:
            return ch

        center = ch.keypoints['nose_tip']

        torso = ["hip_l", "shoulder_l", "hip_r", "shoulder_r", "chest_top", "nose_tip"]
        if all([(x in ch.keypoints) for x in torso]):
            torso_kp = [ch.keypoints[x] for x in torso]
            torso_scale = 0.5*(distance(torso_kp[0], torso_kp[1]) + distance(torso_kp[2], torso_kp[3]))

            if torso_scale < 160.: # nothing to refine, too tiny
                if debug:
                    print("Not refining: too small (%.1f)" % torso_scale)
                return ch

            hip_cx = (ch.keypoints['hip_l'][0]+ch.keypoints['hip_r'][0])/2.
            hip_cy = (ch.keypoints['hip_l'][1]+ch.keypoints['hip_r'][1])/2.
            ctx = ch.keypoints['chest_top'][0]
            cty = ch.keypoints['chest_top'][1]

            axis = vector((hip_cx, hip_cy), ch.keypoints['chest_top'])
            axis_norm = math.sqrt(axis[0]**2 + axis[1]**2)
            axis[0] /= axis_norm
            axis[1] /= axis_norm
            t = (center[0]-ctx)*axis[0] + (center[1]-cty)*axis[1]

            center2 = (ctx + axis[0]*t, cty+axis[1]*t)
            #print(center, center2)
            center = ((center[0]+center2[0])/2., (center[1]+center2[1])/2.)

            dim = axis_norm * 0.5

            tilt = math.atan2(hip_cx-ctx, hip_cy-cty)
        elif ('eye_l' in ch.keypoints) and ('eye_r' in ch.keypoints) and (ch.face_size > 16.):
            el = ch.keypoints['eye_l']
            er = ch.keypoints['eye_r']
            ve = vector(el, er).astype(np.float32)
            tve = np.array([-ve[1],ve[0]])
            #print(ve)
            tilt = math.atan2(ve[1], ve[0])
            center2 = np.array([(el[0]+er[0])/2., (el[1]+er[1])/2.])
            lve  = np.linalg.norm(ve)
            ve /= lve
            t = (center[0]-er[0])*ve[0] + (center[1]-er[1])*ve[1]
            t /= lve
            #print(t)
            center = center2 + 0.5*ve*lve*(1.-t) + tve*(ch.face_size/lve)
            dim = ch.face_size * 3.0 
        else:
            return ch


        with torch.no_grad():
            pose_coord, pose_score, transforms, full_sizes, scales, tilts, full_scale_transforms, xf_images, raw_preds = self.run_model_extended(gpu_im, [(center, tilt, dim, dim),], frame_num, get_raw_preds=True)

        ss_coord = (pose_coord*0.25).astype(int)
        ss_coord[0,:,0] = np.clip(ss_coord[0,:,0], 0, 47)
        ss_coord[0,:,1] = np.clip(ss_coord[0,:,1], 0, 63)
        #raw_weights = raw_preds[0,np.arange(136),ss_coord[0,:,1], ss_coord[0,:,0]]
        #print(raw_weights.shape)
        transform = transforms[0]
        updates = 0

        for k in alphapose_ids:
            name = alphapose_ids[k]
            if not (name in face_keypoint_names):
                continue
            if name in ('nose_tip_rough','ear_l','ear_r'):
                continue
            threshold = 0.1
            if isinstance(k, int):
                #print(k, name, raw_weights[k], pose_score[0,k])
                x,y = pose_coord[0,k]
                mean_pose_score = pose_score[0,k]
            else:
                threshold = 0.2 if k[0]<34 else 0.1
                x = np.mean([pose_coord[0,kk,0] for kk in k])
                y = np.mean([pose_coord[0,kk,1] for kk in k])
                mean_pose_score = np.mean([pose_score[0,kk] for kk in k])
            if mean_pose_score < threshold:
                continue
            if x<0 or y<0 or x>=gpu_im.shape[1] or y>=gpu_im.shape[0]:
                continue

            #if name in ch.keypoints:
            #    del ch.keypoints[name]
            #print(name, mean_pose_score, "vs", "None" if (not name in ch.keypoints) else ch.keypoints[name][2])

            #if (not name in ch.keypoints) or (ch.keypoints[name][2] < mean_pose_score) or (name == 'nose_tip'):
            if True:
                x_ = transform[0][0]*x + transform[0][1]*y + transform[0][2]
                y_ = transform[1][0]*x + transform[1][1]*y + transform[1][2]
                if debug:
                    if not name in ch.keypoints:
                        print("Adding", name, "at", (int(x_), int(y_)), "score %.3f" % mean_pose_score)
                    else:
                        print("Adjusting", name, "from", ch.keypoints[name][:2], "to", (int(x_), int(y_)), "score %.3f -> %.3f" % (ch.keypoints[name][2], mean_pose_score))
                ch.keypoints[name] = (int(x_), int(y_), mean_pose_score)
                # TODO: fix view_keypoints
                updates += 1

                if name=='nose_tip':
                    ch.keypoints['nose_tip_rough'] = (x_, y_, mean_pose_score)

        if debug:
            print(updates, "facial keypoints adjusted")

        if debug: #frame_num>=275:
            img = xf_images[0].clone()
            img[0].add_(0.406)
            img[1].add_(0.457)
            img[2].add_(0.480)
            img = (img*255.).to(torch.uint8).permute(1,2,0)
            img = img.cpu().numpy().astype(np.uint8)[:,:,::-1]

            cv.imshow("Aligner", cv.resize(img, [img.shape[1]*2, img.shape[0]*2]))
            cv.waitKey(-1)

            img2 = raw_preds[0,53, :, :, None]
            img2 = img2.cpu().numpy()
            minval=np.min(img2)
            maxval=np.max(img2)
            #print(img2.shape, img2[0,:20], minval, maxval)
            img2 = ((img2-minval)*255./(maxval-minval)).astype(np.uint8) 
            cv.imshow("Aligner", cv.resize(img2, [img2.shape[1]*8, img2.shape[0]*8]))
            cv.waitKey(-1)

            for k in range(26,94):
                if pose_score[0,k]>0.1:
                    ix = int(pose_coord[0,k,0])
                    iy = int(pose_coord[0,k,1])
                    img[iy, ix, :] = (0, 255, 0)
            
            cv.imshow("Aligner", cv.resize(img, [img.shape[1]*2, img.shape[0]*2]))
            if cv.waitKey(-1)==27:
                exit(0)

        return ch

    def autotag(self, vc, annotate=False, summarize=False, free_rotation=False, device = 0, name = "", first_frame = 0, ground_truth = None, stop_pos = 3000):
        dev = self.dev
        track_history = {}

        debug = False
        #annotate = True

        frame_num = -1

        preferred_orientation = 0

        tracked_characters = {}
        next_character = 0
        last_tracked_frame = -1

        image_prev = None
        t0 = time.time()
        time_zones=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        np.set_printoptions(linewidth=300)
        track_history["last_frame"] = stop_pos
        lend = int(vc.get(cv.CAP_PROP_FRAME_COUNT))
        read_error_count = 0
        while True:
            #if not (frame_num % 10):
            t1 = time.time()
            ret, image = vc.read()
            frame_num += 1
            if annotate or debug or not (frame_num % 500):
                print(frame_num)
            if not ret:
                if lend >= 0 and frame_num < lend:
                    print("ERROR: failed to read", name, "at frame", frame_num, "/", lend)
                if read_error_count >= 5:
                    track_history["video_length"] = frame_num
                    break
                read_error_count += 1
                continue
            if frame_num < first_frame:
                continue
            if frame_num >= stop_pos:
                break

            if frame_num != last_tracked_frame+1:
                tracked_characters = {}

            gpu_im0 = torch.from_numpy(image).to(dev)
            gpu_im0 = fix_brightness(gpu_im0)

            t2 = time.time()
            time_zones[0] += t2-t1

            t1 = time.time()

            img_w = image.shape[1]
            img_h = image.shape[0]

            rot_range = 4 if free_rotation else 1

            detections = run_detector(gpu_im0, rot_range, self.detector, dev, annotate=debug)

            t2 = time.time()
            time_zones[1] += t2-t1

            if all([len(x)==0 for x in detections]):
                continue

            image = gpu_im0.cpu().numpy()

            found_chars_1 = []
            found_chars = []

            with torch.no_grad():
                images = [image_prev, image]

                live_characters = [x for x in tracked_characters if tracked_characters[x].frame_num == frame_num-1]

                t1 = time.time()

                if len(live_characters)>0:
                    H = estimate_mean_displacement(images[0], images[1])
                    if H is not None:
                        xf_images = torch.zeros((len(live_characters), 3, 256, 192), dtype=torch.float32, device=dev)

                        #gpu_im0 = torch.from_numpy(images[1]).to(dev)
                        #gpu_im0 = fix_brightness(gpu_im0)

                        #transforms = []
                        #full_sizes = []
                        #scales = []
                        #full_scale_transforms = []
                        #tilts = []

                        model_input = []
                        for j, c in enumerate(live_characters):
                            last_char = copy.deepcopy(tracked_characters[c])
                            #if last_char.frame_num < frame_num - 1:
                            #    continue
                            if debug:
                                print("Trying to find character id",last_char.id, "with last known frame", last_char.frame_num)
                                if 'nose_tip' in last_char.keypoints:
                                    print('nose_tip', last_char.keypoints['nose_tip'])

                            #if last_char.rot != 0:
                            #    for kp in last_char.keypoints:
                            #        x, y, wt = last_char.keypoints[kp][:3]
                            #        x, y = rot90(x, y, image.shape[1], image.shape[0], (4-last_char.rot) % 4)
                            #        last_char.keypoints[kp] = (x, y, wt)

                            last_char.global_motion(H)
                            last_char.straighten(None, annotate=False)
                            center, tilt, box_width, box_height = last_char.predict_location(image.shape[1], image.shape[0])

                            model_input.append((center, tilt, box_width, box_height))

                            #xf_images, new_transform, full_size, scale, full_scale_transform = gpu_transform_general(xf_images, j, gpu_im0, center, tilt, box_width, box_height)
                            #transforms.append(new_transform)
                            #full_sizes.append(full_size)
                            #scales.append(scale)
                            #tilts.append(tilt)
                            #full_scale_transforms.append(full_scale_transform)

                        pose_coords, pose_scores, transforms, full_sizes, scales, tilts, full_scale_transforms, _ = self.run_model_extended(gpu_im0, model_input, frame_num)

                        #preds = self.pose_model(xf_images)

                        for j in range(len(transforms)):
                            #cropped_box = Box(left=0, top=0, right=192, bottom=256) 
                            #pred = preds[j:j+1]
                            ch = self.construct_character(pose_coords[j], pose_scores[j], box=None, image=image, annotate=debug, transform=transforms[j], gpu_im = gpu_im0, frame_num = frame_num)
                            if (ch is None) or (not ch.valid):
                                if debug:
                                    print("Skipping character", j, "in frame", frame_num)
                                continue
                            ch.tilt = tilts[j]

                            #ch.straighten(gpu_im0, annotate=False)
                            if debug:
                                print("\n\nPredictor: found character with nose", ch.keypoints.get('nose_tip'), "hip_l", ch.keypoints.get('hip_l'), "tilt", ch.tilt, "face_size", ch.face_size, "torso_scale", ch.torso_scale, "\n\n")
                            #for k in ch.keypoints:
                            #     print(k, ch.keypoints[k])

                            scale = scales[j]
                            # todo: call character_view.match?

                            ch.id = -1
                            ch.frame_num = frame_num

                            if True:
                                #for kp in ch.keypoints:
                                #    x, y, s = ch.view_keypoints[kp]
                                #    #print(kp, x, y, scale)
                                #    ch.view_keypoints[kp] = (int(x*scale), int(y*scale), s)
                                full_size = (int(full_sizes[j][0]), int(full_sizes[j][1]))
                                #print(j, ch, full_size)
                                ch.view = gpu_warp_affine(gpu_im0, full_scale_transforms[j], full_size, bilinear=True, alpha=False)
                            else:
                                ch.view = gpu_warp_affine(gpu_im0, transforms[j], (192,256), bilinear=True, alpha=False)

                            if False: #frame_num >= 275:
                                print("Predictor-based detection (character only)")
                                view2 = np.copy(ch.view, order='C')
                                ch.draw(view2)
                                if view2.shape[0]<600:
                                    view2 = cv.resize(view2, [view2.shape[1]*2, view2.shape[0]*2])
                                elif view2.shape[0]>1300:
                                    view2 = cv.resize(view2, [view2.shape[1]//2, view2.shape[0]//2])
                                cv.imshow("Aligner", view2)
                                cv.waitKey(-1)

                                print("Predictor-based detection (full frame)")
                                view2 = np.copy(image, order='C')
                                ch.draw_full(view2)
                                cv.imshow("Aligner", cv.resize(view2, [view2.shape[1]//3, view2.shape[0]//3]))
                                cv.waitKey(-1)

                            ch.straighten(gpu_im0, annotate=False)

                            if False: #frame_num >= 275:
                                print("Predictor-based detection (character only, after straighten)")
                                view2 = np.copy(ch.view, order='C')
                                ch.draw(view2)
                                if view2.shape[0]<600:
                                    view2 = cv.resize(view2, [view2.shape[1]*2, view2.shape[0]*2])
                                elif view2.shape[0]>1300:
                                    view2 = cv.resize(view2, [view2.shape[1]//2, view2.shape[0]//2])
                                cv.imshow("Aligner", view2)
                                cv.waitKey(-1)

                                print("Predictor-based detection (full frame)")
                                view2 = np.copy(image, order='C')
                                ch.draw_full(view2)
                                cv.imshow("Aligner", cv.resize(view2, [view2.shape[1]//3, view2.shape[0]//3]))
                                cv.waitKey(-1)


                            ch.body_box = Box(0, 0, 0, 0)
                            ch.head_box = Box(0, 0, 0, 0)
                            #if frame_num >= 275:
                            #ch = self.face_refine(gpu_im0, ch, frame_num)

                            found_chars_1.append(ch)

                        #if annotate:
                        if debug:
                            print("Prediction pass found", len(found_chars_1), "characters")
                t2 = time.time()
                time_zones[2] += t2-t1

                t1 = time.time()
                for rot in range(rot_range):
                    #if rot != 3:
                    #    continue
                    v = detections[rot]

                    if len(v)==0:
                        #print("No boxes detected at", rot)
                        continue

                    #if annotate:
                    if debug:
                        print("Rot", rot)
                    
                    #t1 = time.time()

                    if rot==0:
                        #rotated_image = image
                        gpu_im = gpu_im0
                        rot_img_w = img_w
                        rot_img_h = img_h
                        #img_w = image.shape[1]
                        #img_h = image.shape[0]
                    else:
                        #rotated_image = np.rot90(image, rot) #np.copy(np.rot90(image, rot), order='C')
                        gpu_im = torch.clone(torch.rot90(gpu_im0, rot, [0,1]), memory_format=torch.contiguous_format)
                        #print(gpu_im.stride)
                        if (rot & 1):
                            rot_img_w = img_h
                            rot_img_h = img_w
                        else:
                            rot_img_w = img_w
                            rot_img_h = img_h

                    cropped_boxes=[]

                    #xf_images = torch.zeros((len(v), 3, 256, 192), dtype=torch.float32, device=dev)

                    # Pad the boxes that end on the image boundary.
                    #
                    # This should hopefully help with correct detection of partially cut-off shapes (the model should correctly infer keypoints beyond the boundary)
                    for j in range(len(v)):
                        box = v[j]
                        w = box.width
                        h = box.height
                        if box.left <= rot_img_w * 0.02:
                            box.left -= w / 4
                        if box.right >= rot_img_w * 0.98:
                            box.right += w / 4
                        if box.top <= rot_img_h * 0.02:
                            box.top -= h / 4
                        if box.bottom >= rot_img_h * 0.98:
                            box.bottom += h / 4
                        v[j] = box

                    pose_coords, pose_scores = self.run_model_simple(gpu_im, v, frame_num)

                    #for j in range(len(v)):
                    #    box = v[j]
                    #    xf_images, cropped_box = gpu_transform(xf_images, j, gpu_im, box, rgb=True, extend=True)
                    #    cropped_boxes.append(cropped_box)#, padded_cropped_box))
                    #preds = self.pose_model(xf_images)

                    if False:#frame_num>=285:
                        for it in [0]:
                            if it==1:
                                for j in range(len(v)):
                                    box = v[j]
                                    xf_images, _ = gpu_transform(xf_images, j, gpu_im, box, flip_rgb = False)
                                preds = self.pose_model(xf_images)
                            if it==2:
                                for j in range(len(v)):
                                    box = v[j]
                                    xf_images, _ = gpu_transform(xf_images, j, gpu_im, box, flip_rgb = True, extend = True)
                                preds = self.pose_model(xf_images)

                            disp = xf_images.permute([2,0,3,1]).cpu().numpy().reshape([256,len(v)*192,3])
                            disp[:,:,0]+=0.406
                            disp[:,:,1]+=0.457
                            disp[:,:,2]+=0.480
                            disp = (disp*255.).astype(np.uint8)[:,:,::-1]

                            cropped_box = Box(left=0, top=0, right=192, bottom=256)

                            for j in range(len(v)):
                                pose_coords_body_foot, pose_scores_body_foot = heatmap_to_coord_simple(preds[j,:26], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)
                                pose_coords_face_hand, pose_scores_face_hand = heatmap_to_coord_simple_regress(preds[j,26:], (cropped_box.left, cropped_box.top, cropped_box.right, cropped_box.bottom), hm_shape=self.hm_size, norm_type=self.norm_type)

                                pose_coord = np.concatenate((pose_coords_body_foot, pose_coords_face_hand), axis=0)
                                pose_score = np.concatenate((pose_scores_body_foot, pose_scores_face_hand), axis=0)
                                count = 0
                                score_sum = 0
                                for k in range(136):
                                    score_sum += pose_score[k]
                                    threshold = 0.2 if k<26 else 0.1
                                    if pose_score[k] > threshold:
                                        count += 1
                                        ix = int(pose_coord[k,0])
                                        iy = int(pose_coord[k,1])
                                        if ix>=0 and iy>=0 and ix<192 and iy<256:
                                            disp[iy, ix, :] = (0, 0, 255)
                            print("flip", it==0, count, score_sum)
                            cv.imshow("Aligner", cv.resize(disp, (disp.shape[1]*2,disp.shape[0]*2)))
                            cv.waitKey(-1)

                    #print(xf_images[0].shape, preds.shape)

                    for j in range(len(v)):
                        box = v[j]
                        #padded_box = padded_boxes[j]
                        #cropped_box = cropped_boxes[j]
                        #padded_cropped_box = cropped_boxes[j][1]
                        #pred = preds[j:j+1]
                        if debug:
                            print(frame_num, rot, j, box)
                        ch = self.construct_character(pose_coords[j], pose_scores[j], box, image, annotate=debug, rot=rot, frame_num = frame_num, gpu_im = gpu_im0)
                        if ch is None:
                            continue

                        #ch_padded = self.construct_character(preds[j*2+1], padded_box, padded_cropped_box, image, annotate=True, rot=rot)
                        if debug:
                            print("\n\nYOLO: found character with nose", ch.keypoints.get('nose_tip'), "hip_l", ch.keypoints.get('hip_l'), "face_size", ch.face_size, "torso_scale", ch.torso_scale, "\n\n")
                        #for k in ch.keypoints:
                        #    print(k, ch.keypoints[k], ch.view_keypoints[k])
                        #print("With padding:")
                        #if ch_padded is None:
                        #    print("None")
                        #else:
                        #    for k in ch_padded.keypoints:
                        #        print(k, ch_padded.keypoints[k])

                        if False: #frame_num>=285:
                            print("YOLO detection (character only)")
                            ch.view=np.copy(np.rot90(image[ch.body_box.top:ch.body_box.bottom, ch.body_box.left:ch.body_box.right, :], rot), order='C')
                            view2 = np.copy(ch.view, order='C')
                            ch.draw(view2)
                            if view2.shape[0]>1400:
                                view2=cv.resize(view2, [view2.shape[1]//2, view2.shape[0]//2])
                            cv.imshow("Aligner", view2)
                            cv.waitKey(-1)

                            print("YOLO detection (full frame)")
                            view2 = np.copy(image, order='C')
                            ch.draw_full(view2)
                            cv.imshow("Aligner", cv.resize(view2, [view2.shape[1]//3, view2.shape[0]//3]))
                            cv.waitKey(-1)

                        if not ch.valid:
                            if debug:
                                print("Character rejected by filters") 
                            continue


                        #threshold = 0.125*min(ch.body_box.width, ch.body_box.height)

                        #t1 = time.time()

                        if annotate:
                            ch.view=np.copy(np.rot90(image[ch.body_box.top:ch.body_box.bottom, ch.body_box.left:ch.body_box.right, :], rot), order='C')

                        ch.straighten(gpu_im0, annotate=False)

                        #if annotate:

                        #print("Retaining")
                        # If straighten did not fill ch.view (there is no tilt or the image is poor), we stick with the original crop.
                        if ch.view is None:
                            ch.view=np.copy(np.rot90(image[ch.body_box.top:ch.body_box.bottom, ch.body_box.left:ch.body_box.right, :], rot), order='C')

                        if ch.view.shape[1] >= 3.0*ch.view.shape[0]: # image is _very_ wide; this normally happens because we fail to correctly determine orientation
                            continue

                        if annotate:
                            view2 = np.copy(ch.view, order='C')
                            ch.draw(view2)
                            cv.imshow("Aligner", view2)
                            cv.waitKey(-1)

                        if not (ch.view.shape[0]>=16 and ch.view.shape[1]>=16):
                            print("ERROR: somehow produced a view that is too small", ch.view.shape)
                            print(image.shape, ch.body_box, rot)
                            ch.straighten(gpu_im0, annotate=True)
                            exit(0)

                        #t2 = time.time()
                        #time_zones[5] += t2-t1

                        ch.frame_num = frame_num
                        found_chars_1.append(ch)
            t2 = time.time()
            time_zones[3] += t2-t1

            t1 = time.time()
            if debug:
                print("\nFound", len(found_chars_1), "possible characters\n")
            for nch,ch in enumerate(found_chars_1):
                save_pos = None
                dup = False
                for j,prev_ch in enumerate(found_chars):
                    if debug:
                        print("Checking against", j, prev_ch)
                    delta = ch.match(prev_ch, tol=1.0, annotate=debug)
                    if debug:
                        print(delta)
                    if False: #annotate:
                        disp = np.copy(image, order='C')
                        principals = ['nose_tip', 'shoulder_l', 'shoulder_r', 'ear_l', 'ear_r', 'chest_top', 'hip_l', 'hip_r']
                        #print("Matching", ch.body_box, "to", prev_ch.body_box, "delta", delta)
                        for p in principals:
                            if p in ch.keypoints:
                                x,y,s = ch.keypoints[p]
                                cv.circle(disp, (x,y), 4, (0,255,0), -1)
                            if p in prev_ch.keypoints:
                                x,y,s = prev_ch.keypoints[p]
                                cv.circle(disp, (x,y), 4, (255,0,0), -1)
                        cv.imshow("Aligner", cv.resize(disp, (disp.shape[1]//2, disp.shape[0]//2)))
                        cv.waitKey(-1)
                    if delta is not None: # and delta < threshold:
                        dup = True
                        #if annotate:
                        #print("Rejecting (duplicate)")
                        if len(ch.keypoints) > len(prev_ch.keypoints):
                            #print("Replacing:", len(ch.keypoints), len(prev_ch.keypoints))
                            #found_chars[j] = ch
                            save_pos = j
                        break

                if dup and (save_pos is None):
                    if debug:
                        print(nch, "Duplicate & worse")
                    continue

                if save_pos is not None:
                    if debug:
                        print(nch, "Duplicate & better")
                    found_chars[save_pos] = ch
                else:
                    if debug:
                        print(nch, "Retained")
                    found_chars.append(ch)

            #if frame_result is None:
            #if annotate:
            if debug:
                print(len(found_chars), "found in the frame, ", len(tracked_characters), "being tracked")
            if len(found_chars) == 0:
                continue

            H = None
            if image_prev is not None and len(tracked_characters)>0:
                # Estimate mean displacement between the previous and current frame.
                # This is used to detect if the camera was rotated.
                H = estimate_mean_displacement(image_prev, image)
                if H is not None:
                    for ch_id in tracked_characters:
                        tracked_characters[ch_id] = copy.deepcopy(tracked_characters[ch_id])
                        old_box = copy.copy(tracked_characters[ch_id].body_box)
                        tracked_characters[ch_id].global_motion(H)
                        new_box = tracked_characters[ch_id].body_box
                        if annotate:
                            print("Tracking", tracked_characters[ch_id].id, "from", old_box, "to", new_box)

            image_prev = image

            new_characters = {}

            def record_new_char(ch):
               nonlocal new_characters, next_character
               ch.id = next_character
               new_characters[ch.id] = (ch, 0.0)
               next_character += 1


            #print(tracked_characters)
            if debug:
                print("====\n")
                print("Checking", len(found_chars), "chars against currently tracked", len(tracked_characters), "chars")

            for num, newch in enumerate(found_chars):
                # Check against currently tracked characters.
                # If there is a character whose last known boxes overlap the current box, identify this as the same character, 
                # and update the current box. (NOTE: there may be multiple characters with overlapping boxes, so we need to check all of them)
                # For simplicity, we don't do any other checks (there's a small risk that we misidentify the character).
                # If preferred orientation got changed, reset everything.
                # If no one matches, create a new character.
                #if annotate:
                if debug:
                    print("Matching character", num, newch.body_box, newch.keypoints.get('nose_tip'))
                best_character = None
                for ch_id in tracked_characters:
                    ch = tracked_characters[ch_id]
                    frame_gap = newch.frame_num-(ch.frame_num+1)
                    tol = 2.0 * math.pow(0.5, frame_gap)  # If the character was not detected in the last frame, require it to be closer.

                    if len(found_chars)==1 and len(tracked_characters)==1:
                        tol = 4.0

                    match = ch.match(newch, tol=tol, annotate=annotate)
                    #if annotate:
                    #print(" => ", ch.id, ch.body_box, match)
                    if match is None:
                        continue
                    if (best_character is None or match<best_character[0]):
                        best_character = (match, ch_id)
                if debug:
                    print("Best match:", best_character)
                if best_character is None:
                    record_new_char(newch)
                else:
                    # it is possible that the resulting mapping is not 1:1 - we have two or more 'detected' characters mapped to the same 'tracked' character.
                    if best_character[1] in new_characters:
                        if new_characters[best_character[1]] is not None:
                            #print("WARNING: non-1-to-1 character mapping detected")
                            if new_characters[best_character[1]][1] < best_character[0]: # previously checked character is a better match
                                if debug:
                                    print("Dropping")
                                #record_new_char(newch)
                            else:
                                if debug:
                                    print("Replacing")
                                #ch = new_characters[best_character[1]][0]
                                #record_new_char(ch)
                                #new_characters[best_character[1]] = (newch, best_character[0])
                                if new_characters[best_character[1]][1] < 0.5*best_character[0]: # previously checked character is a much better match
                                    record_new_char(newch)
                                elif new_characters[best_character[1]][1] > 2*best_character[0]: # this is a much better match
                                    ch = new_characters[best_character[1]][0]
                                    newch.id = ch.id
                                    record_new_char(ch)
                                    #ch.id = next_character
                                    new_characters[best_character[1]] = (newch, best_character[0])
                                else:
                                    # discard both findings
                                    new_characters[best_character[1]] = None
                    else:
                        #newch.id = new_characters[best_character[1]].id
                        new_characters[best_character[1]] = (newch, best_character[0])
                        if debug:
                            print("Recording")

            for ch_id in tracked_characters:
                if ch_id in new_characters:
                    continue
                if tracked_characters[ch_id].frame_num+3 < frame_num: # Drop if it is too old
                    continue
                new_characters[ch_id] = (tracked_characters[ch_id], 0.0)

            for ch_id in new_characters:
                if new_characters[ch_id] is not None:
                    new_characters[ch_id][0].id = ch_id

            tracked_characters = {x: new_characters[x][0] for x in new_characters if new_characters[x] is not None}
            if debug:
                print(len(tracked_characters), "currently tracked characters")

            for ch_id in tracked_characters:
                if tracked_characters[ch_id].frame_num != frame_num:
                    continue
                if not ch_id in track_history:
                    track_history[ch_id] = [copy.deepcopy(tracked_characters[ch_id])]
                else:
                    track_history[ch_id].append(tracked_characters[ch_id])

            #print(tracked_characters)

            if annotate and len(tracked_characters)>0:
                #rot = preferred_orientation
                #if rot==0:
                annotated_image = np.copy(image)
                #else:        
                #    annotated_image = np.copy(np.rot90(image, rot), order='C')

                for ch_id in tracked_characters:
                    ch = tracked_characters[ch_id]
                    if ch.frame_num != frame_num:
                        print("tracked char", ch_id, ": not showing (last seen in", ch.frame_num, ")")
                        continue
                    else:
                        print("tracked char", ch_id, ": showing", ch.body_box)
                    body_box = ch.body_box
                    head_box = ch.head_box
                    if body_box.width<1.0:
                        body_box = bounding_box(ch.keypoints.values())
                    draw_bounding_box(annotated_image, body_box, color=(0,0,0))
                    draw_bounding_box(annotated_image, head_box, color=(0,255,0))
                    cv.putText(annotated_image, str(ch_id), (body_box.left, body_box.top), cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv.imshow("Aligner", cv.resize(annotated_image, (annotated_image.shape[1]//2,annotated_image.shape[0]//2)))
                c=cv.waitKey(-1)
                if c==27:
                    exit(0)

            t2 = time.time()
            time_zones[6] += t2-t1
            last_tracked_frame = frame_num

            #if frame_num >= 295:
            #    exit(0)

        keys = list(track_history.keys())

        #discard_box_size = [100,100]
        #min_reported_size = [100,100]
        #min_reported_head = [50,60]

        n_adults = 0
        n_kids = 0

        do_filtering = True

        #print(len(track_history), "characters tracked at the end of the video")
        if do_filtering:
            for k in keys:
                if isinstance(k, str):
                    continue
                if summarize:
                    print(k, ": frames", [x.frame_num for x in track_history[k]])
                if len(track_history[k])<4:
                    if summarize:
                        print("Dropping character", k, "(only", len(track_history[k]), "frames)")
                    track_history.pop(k)
                    continue
                elbow_count = 0
                max_box_size = [0,0]
                max_head_size = [0,0]

                face_count = 0

                face_sizes = []
                torso_scales = []

                for t in track_history[k]:
                    if t.has_face:
                        face_count += 1
                    if t.face_size > 0.0:
                        face_sizes.append(t.face_size)
                    if t.torso_scale > 0.0:
                        torso_scales.append(t.torso_scale)

                    max_box_size[0] = max(max_box_size[0], t.body_box.width)
                    max_box_size[1] = max(max_box_size[1], t.body_box.height)
                    max_head_size[0] = max(max_head_size[0], t.head_box.width)
                    max_head_size[1] = max(max_head_size[1], t.head_box.height)
                    if 'elbow_l' in t.keypoints or 'elbow_r' in t.keypoints:
                        elbow_count += 1

                # We initially record the character, even if the face is completely invisible. (Many characters are turned sideways part or most of the time.)
                # But we are really interested in the ones whose face we see at least briefly.
                if face_count < 2:
                    if summarize:
                        print("Dropping character", k, "(only", face_count, "faces)")
                    track_history.pop(k)
                    continue

                if len(torso_scales)==0:
                    track_history.pop(k)
                    continue

                torso_scales.sort()
                face_sizes.sort()

                if torso_scales[len(torso_scales)//2] < self.min_reported_torso:
                    track_history.pop(k)
                    continue

                if len(face_sizes)>0 and face_sizes[len(face_sizes)//2] < self.min_reported_face:
                    track_history.pop(k)
                    continue

                #self.min_reported_face:

                # if there are too few frames with visible elbows (considering that some will be false positives),
                # we don't have the view of the whole body. Drop the character.
                if elbow_count < 0.25*len(track_history[k]):
                    if summarize:
                        print("Dropping character", k, "(too few elbows:", elbow_count, "of", len(track_history[k]), ")")
                    track_history.pop(k)
                    continue
                #if max_box_size[0]<self.min_reported_size or max_box_size[1]<self.min_reported_size:
                #    if summarize:
                #        print("Dropping character", k, "(too small)")
                #    track_history.pop(k)
                #    continue
                #if max_head_size[0]<min_reported_head[0] or max_head_size[1]<min_reported_head[1]:
                #    if summarize:
                #        print("Dropping character", k, "(head too small)")
                #    track_history.pop(k)
                #    continue
                mean_kid_score = float(sum([x.kid_score for x in track_history[k]])) / len(track_history[k])
                n_adults += (mean_kid_score < -1.0)
                n_kids += (mean_kid_score > 1.0)


        #track_history = {x: track_history[x] for x in track_history if len(track_history[x])>=5}
        nviews = sum([len(track_history[x]) for x in track_history if not isinstance(x, str)])
        nchars = sum([1 for x in track_history if not isinstance(x, str)])

        t3 = time.time()
        print("%d characters (presumed %d adults, %d kids)" % (nchars, n_adults, n_kids),
            "successfully tracked for a total of", nviews, "views in %.3f s" % (t3-t0), [("%.3f" % x) for x in time_zones], "= %.3f" % sum(time_zones))

        if summarize:
            for ch in track_history:
                if isinstance(ch, str):
                    continue
                track = track_history[ch]
                print(track[0].id, ":", len(track), "views")
                print([x.frame_num for x in track])
                max_pos = 0
                max_count = 0
                for j in range(len(track)):
                    #head_box = list([int(x) for x in head_box])
                    c = track[j]
                    box = c.body_box
                    head_box = c.head_box
                    im = c.view
                    #adj_head_box = (head_box[0]-box[0], head_box[1]-box[0], head_box[2]-box[2], head_box[3]-box[2])
                    #if False:
                    #sh1, sh2 = get_sharpness(im[adj_head_box[2]:adj_head_box[3], adj_head_box[0]:adj_head_box[1]], d=4)
                    #print(j, "Sharpness:", sh1, sh2)
                    #if sh1<0.5 or sh2<0.5:
                    #    continue
                    if len(c.keypoints)>max_count:
                        max_count = len(c.keypoints)
                        max_pos = j
                print("best view:", max_pos, " = frame ", track[max_pos].frame_num, " with ", len(track[j].keypoints), "keypoints")
                #print(track_history[ch][0].keypoints)

                hl_ratios = [c.head_leg_ratio for c in track_history[ch] if c.head_leg_ratio>0.0]
                ht_ratios = [c.head_torso_ratio for c in track_history[ch] if c.head_torso_ratio>0.0]
                median_hl_ratio = np.median(hl_ratios) if len(hl_ratios)>0 else -1
                median_ht_ratio = np.median(ht_ratios) if len(ht_ratios)>0 else -1
                print(median_hl_ratio, median_ht_ratio, "head-leg and head-torso ratios")
                mean_kid_score = float(sum([x.kid_score for x in track])) / len(track)
                print("Mean kid score", mean_kid_score)

                for j in range(len(track)):
                    c = track[j]
                    box = c.body_box
                    head_box = c.head_box
                    im = np.copy(c.view, order='C')
                    print("frame=", c.frame_num, "body=", box, "head=", head_box, c.keypoints)
                    """

                    for link in alphapose_links_torso:
                        if link[0] in c.keypoints and link[1] in c.keypoints:
                            x1, y1, _ = c.keypoints[link[0]]
                            x2, y2, _ = c.keypoints[link[1]]
                            x1 -= box[0]
                            y1 -= box[2]
                            x2 -= box[0]
                            y2 -= box[2]
                            cv.line(im, (x1,y1), (x2,y2), (0,255,0), 2)

                    for link in alphapose_links_head:
                        if link[0] in c.keypoints and link[1] in c.keypoints:
                            x1, y1, _ = c.keypoints[link[0]]
                            x2, y2, _ = c.keypoints[link[1]]
                            x1 -= box[0]
                            y1 -= box[2]
                            x2 -= box[0]
                            y2 -= box[2]
                            cv.line(im, (x1,y1), (x2,y2), (255,0,0), 2)

                    for kp in c.keypoints:
                        x,y, wt = c.keypoints[kp]
                        x -= box[0]
                        y -= box[2]
                        im[y:min(y+4,im.shape[0]), x:min(x+4,im.shape[1]), :] = (255,0,int(wt*255))

                    adj_head_box = (head_box[0]-box[0], head_box[1]-box[0], head_box[2]-box[2], head_box[3]-box[2])
                    sh1, sh2 = get_sharpness(c.view[adj_head_box[2]:adj_head_box[3], adj_head_box[0]:adj_head_box[1]], d=4)
                    print("Sharpness: %.4f %.4f, ratios: %.4f %.4f" % (sh1, sh2, c.head_leg_ratio, c.head_torso_ratio))
                    """
                    view = np.copy(im, order='C')
                    c.draw(view)

                    cv.imshow("Aligner", view)
                    ch = cv.waitKey(-1)
                    if ch==27:
                        exit(0)

        return track_history

def get_body(image, char, color_shift=None):
    dev = torch.device("cuda:0")
    #char.straighten(None, True)
    char.tilt = math.atan2(char.sol[0,1], char.sol[0,0])

    #if char.rot & 1:
    #    base_shape = (base_shape[1], base_shape[0])
    #image = np.copy(np.rot90(image, char.rot), order="C")

    center, tilt, box_width, box_height = char.predict_location(0, 0, pad_factor = 0.125, bounds_check = False)
    #char.sol = char.view_transform()
    #native_tilt = math.atan2(char.sol[0,1], char.sol[0,0])
    #print("tilt", char.tilt, "rot", char.rot)
    #print("sol", char.sol)
    #tilt -= native_tilt
    tilt = 0.0

    w = image.shape[1]
    h = image.shape[0]

    # 'sol' maps keypoints -> view_keypoints.
    # It is normally a pure rotation by 'native_tilt' and translation, so that the character's center is mapped to image.shape[1]/2, image.shape[0]/2
    # vx = sol[0,0]*(x-old_center.x) + sol[0,1]*(y-old_center.y) + sol[0,2] + sol[0,0]*old_center.x + sol[0,1]*old_center.y
    # ...
    # w/2 = sol[0,2] + sol[0,0]*old_center.x + sol[0,1]*old_center.y
    sol = char.sol
    center_x = sol[0,0]*center[0] + sol[0,1]*center[1] + sol[0,2]
    center_y = sol[1,0]*center[0] + sol[1,1]*center[1] + sol[1,2]
    center = (center_x, center_y)
    #print("center", center, "shape", image.shape)

    #print(center, tilt, box_width, box_height)
    xf_images = torch.zeros((1, 3, 256, 192), dtype=torch.float32, device=dev)
    gpu_im = torch.from_numpy(image).to(dev)
    #gpu_im = fix_brightness(gpu_im)
    image = gpu_im.cpu().numpy()
    #TODO: does this work if char.rot is not 0?
    xf_images, new_transform, full_size, scale, full_scale_transform = gpu_transform_general(xf_images, 0, gpu_im, center, tilt, box_width, box_height)
    img = xf_images[0].clone()
    img[0].add_(0.406)
    img[1].add_(0.457)
    img[2].add_(0.480)
    img = (img*255.).to(torch.uint8).permute(1,2,0)
    img = img.cpu().numpy().astype(np.uint8)[:,:,::-1]

    alpha = np.zeros(img.shape, dtype=float)
    #print(new_transform)
    det = new_transform[0][0]*new_transform[1][1]-new_transform[0][1]*new_transform[1][0]
    inv_trans = [[new_transform[1][1]/det, new_transform[1][0]/det, new_transform[0][2]],
        [new_transform[0][1]/det, new_transform[0][0]/det, new_transform[1][2]]]
    #print(inv_trans)
    #print("rot", char.rot)

    links_torso=[
        ("shoulder_l","chest_top", 2.0),
        ("shoulder_r","chest_top", 2.0),
        ("shoulder_l","elbow_l", 1.0),
        ("shoulder_r","elbow_r", 1.0),
        ("elbow_l","wrist_l", 1.0),
        ("elbow_r","wrist_r", 1.0),
        ("chest_top","hip_l", 2.0),
        ("chest_top","hip_r", 2.0),
        ("shoulder_l","hip_l", 2.0),
        ("sohulder_r","hip_r", 2.0),
        ("hip_l","knee_l", 1.5),
        ("hip_r","knee_r", 1.5),
        ("knee_l","ankle_l", 1.5),
        ("knee_r","ankle_r", 1.5)
    ]
    xc = np.arange(img.shape[1])[None,:]
    yc = np.arange(img.shape[0])[:,None]

    face_kps = []

    for kp in face_keypoint_names:
        if not kp in char.keypoints:
            continue
        x,y, _ = char.view_keypoints[kp]
        #if char.rot != 0:
        #    x, y = rot90(x, y, image.shape[1], image.shape[0], (4-char.rot)%4, mode=0)
        x1 = inv_trans[0][0]*(x-new_transform[0][2]) + inv_trans[0][1]*(y-new_transform[1][2])
        y1 = inv_trans[1][0]*(x-new_transform[0][2]) + inv_trans[1][1]*(y-new_transform[1][2])
        check_x = x1*new_transform[0][0]+y1*new_transform[0][1]+new_transform[0][2]
        check_y = x1*new_transform[1][0]+y1*new_transform[1][1]+new_transform[1][2]
        r = (xc-x1)**2 + (yc-y1)**2
        s = 128. if ('ear_' in kp) else 32.
        r = np.exp(-r/s)
        r = np.minimum(1.0, 2*r)
        #print(x,y,"=>",x1,y1,"=>",check_x,check_y)
        alpha = np.maximum(alpha, r[:,:,None])
        face_kps.append((x,y))

    def draw_line(alpha, a, b, width):
        x, y = a
        #x, y, _ = char.view_keypoints[a]
        #if char.rot != 0:
        #    x, y = rot90(x, y, image.shape[1], image.shape[0], (4-char.rot)%4, mode=0)
        x1 = inv_trans[0][0]*(x-inv_trans[0][2]) + inv_trans[0][1]*(y-inv_trans[1][2])
        y1 = inv_trans[1][0]*(x-inv_trans[0][2]) + inv_trans[1][1]*(y-inv_trans[1][2])
        x, y = b
        #x, y, _ = char.view_keypoints[b]
        #if char.rot != 0:
        #    x, y = rot90(x, y, image.shape[1], image.shape[0], (4-char.rot)%4, mode=0)
        x2 = inv_trans[0][0]*(x-inv_trans[0][2]) + inv_trans[0][1]*(y-inv_trans[1][2])
        y2 = inv_trans[1][0]*(x-inv_trans[0][2]) + inv_trans[1][1]*(y-inv_trans[1][2])
        #cv.line(alpha, (int(x1),int(y1)),(int(x2),int(y2)), width
        #print(x1,y1,x2,y2)
        v = np.array([x2-x1,y2-y1])
        L = np.linalg.norm(v)
        if L<0.01:
            return alpha
        v /= L

        t = (xc-x1)*v[0]+(yc-y1)*v[1]
        t = np.maximum(0, np.minimum(L, t))
        #nearest = np.stack([x1+t*v[0], y1+t*v[1]], axis=2)
        r = (x1+t*v[0]-xc)**2 + (y1+t*v[1]-yc)**2
        r = np.exp(-r/(32.*width*width))
        r = np.minimum(1.0, 2*r)

        return np.maximum(alpha, r[:,:,None])


    #if 'chest_top' in char.keypoints and len(face_kps)>=5:
    if all([x in char.keypoints for x in ('chest_top', 'ear_l', 'ear_r')]):
        #mean_x = np.mean([x[0] for x in face_kps])
        #mean_y = np.mean([x[1] for x in face_kps])
        x1, y1, _ = char.view_keypoints['chest_top']
        x2, y2, _ = char.view_keypoints['ear_l']
        x3, y3, _ = char.view_keypoints['ear_r']
        mean_x = (x2+x3)/2
        mean_y = (y2+y3)/2
        alpha = draw_line(alpha, (x1,y1), (mean_x+(mean_x-x1),mean_y+(mean_y-y1)), 3.0)

    for a, b, width in links_torso:
        if not ((a in char.keypoints) and (b in char.keypoints)):
            continue
        # 'new_transform[0]' maps NN-space coordinates (0..192,0..256) to global frame 
        x1, y1, _ = char.view_keypoints[a]
        x2, y2, _ = char.view_keypoints[b]
        alpha = draw_line(alpha, (x1,y1), (x2,y2), width)

    img = img.astype(np.float32)
    if color_shift is not None:
        img = img*(1./255.)
        img += color_shift[None, None, :]
        img = np.clip(img, 0, 1)
        img = img*255.

    img = img*alpha + 128.*(1.-alpha)
    img = img.astype(np.uint8)

    return img, (alpha*255.).astype(np.uint8)

def annotate_image(im, c):
    #box = c.body_box
    #head_box = c.head_box
    #print(box)
    #if im is not None:
    #    if c.rot==0:
    #        im2 = im
    #    else:        
    #        im2 = np.copy(np.rot90(im, c.rot), order='C')
    #
    #    view = np.copy(im2[box[2]:box[3], box[0]:box[1], :], order='C')
    #else:
    view = np.copy(im, order='C')
    c.draw(view)
    #print("frame=", c.frame_num, "body=", box, "head=", head_box)#, c.keypoints)

    #adj_head_box = (head_box[0]-box[0], head_box[1]-box[0], head_box[2]-box[2], head_box[3]-box[2])
    #sh1, sh2 = get_sharpness(view[adj_head_box[2]:adj_head_box[3], adj_head_box[0]:adj_head_box[1]], d=4)

    #draw_bounding_box(view, adj_head_box)#(box[0],box[2],box[1],box[3]))
    #print("Sharpness: %.4f %.4f, ratios: %.4f %.4f" % (sh1, sh2, c.head_leg_ratio, c.head_torso_ratio))

    return view

    """
    DETECTION CRITERIA:

    * Common conditions:
    - Minimum 5 frames sequence length
    - Negligible defocus or motion blur

    * Class 1: good quality face:
    - Minimum 200 px size (outer dimension of the bounding box containing all facial features)
    - Minimum 30% of high-confidence features

    * Class 2: good quality body:
    - Minimum 400 px size (outer dimension of the bounding box containing all features)
    - Minimum 30% of high confidence facial features
    - At least one of each of the 6 symmetrical features in torso_tags is visible in each frame

    """


class FaceTransformer(nn.Module):
    def __init__(self, do_attn, do_attn_v2, do_embed, do_ln_down, do_ln_up, do_dense_up):
        super().__init__()
        # input: 512x512x4
        in_channels = 12
        out_channels = 8
        conv_count = 8
        dense_count = 4
        convs = []
        downlns = []

        self.do_embed = do_embed
        self.do_ln_down = do_ln_down
        self.do_ln_up = do_ln_up
        self.do_dense_up = do_dense_up

        w = 0
        for j in range(conv_count):
            convs.append(ConvAttnLayer(in_channels=in_channels, out_channels=out_channels, do_attn = do_attn, do_attn_v2 = do_attn_v2 and (j>=3), padding='same'))
            downlns.append(nn.LayerNorm([out_channels, 256//(2**j), 256//(2**j)]))
            if j >= 6:
                w += out_channels
            in_channels = out_channels
            out_channels *= 2
        self.convs = nn.ModuleList(convs)
        self.downlns = nn.ModuleList(downlns)
        

        dense = []

        in_channels = w
        out_channels = in_channels
        print("Face transformer encoded state:", in_channels, "elements")
        for j in range(dense_count):
            dense.append(nn.Linear(in_channels, out_channels))
            in_channels = out_channels
        self.dense = nn.ModuleList(dense)

        # upsampling convolutions

        out_channels = in_channels
        upconvs = []
        uplns = []

        coord_embeddings = []
        for j in range(conv_count):
            if j==conv_count-1:
                out_channels = 4
            if do_dense_up:
                # Strictly speaking, this is the same as a 1x1 convolution
                upconvs.append(nn.Linear(in_channels+(14 if (j>=2 and do_embed) else 0), out_channels))
            else:
                upconvs.append(nn.Conv2d(in_channels+(14 if (j>=2 and do_embed) else 0), out_channels, kernel_size=3, padding='same'))
            uplns.append(nn.LayerNorm([out_channels, 2**(j+2), 2**(j+2)]))
            in_channels = out_channels
            out_channels //= 2
            if out_channels < 4:
                out_channels = 4

        self.final_dense = nn.Linear(8, 4)

        self.upconvs = nn.ModuleList(upconvs)
        self.uplns = nn.ModuleList(uplns)

        # Q: What is the best operation to put between the conv layers and the dense layers?
        # * Flattening problem: translation dependence (if I simply flatten, feeding the same image but shifted by a few pixels gives a different result)
        # * Any sort of pooling: loses information (each individual element in the output of convolution layers is only dependent on a small part of the input image)

    def forward(self, x):
        x = log_scale_hsv_2(x)
        dense_input = []
        for j in range(len(self.convs)):
            x = self.convs[j](x)
            if self.do_ln_down:
                x = self.downlns[j](x)
            x = torch.nn.functional.gelu(x)
            if j >= 6:
                dense_input.append(torch.mean(x, axis=(2,3)))

        dense_input = torch.concatenate(dense_input, axis=1)

        for j in range(len(self.dense)):
            x = self.dense[j](dense_input)
            if j != len(self.dense)-1:
                x = torch.nn.functional.gelu(x)

        x = x[:,:,None,None]
        shift = x[:, -9:-4, :, :] * 0.1
        global_state = x[:,-4:,:,:]
        preds = x[:, -12:-9, 0, 0]
        x = x.repeat(1,1,2,2)
        #print(x.shape)

        for j in range(len(self.upconvs)):
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', antialias=False)
            if j>=2 and self.do_embed:
                #dim = 2**(j+2)
                
                xcoord = torch.arange(x.shape[3], device=x.device)[None,None,None,:] * ( 1. / x.shape[2])
                ycoord = torch.arange(x.shape[2], device=x.device)[None,None,:,None] * ( 1. / x.shape[2])

                xcoord_ = xcoord*(1.+shift[:,0:1,:,:]) + ycoord*shift[:,1:2, :, :] + shift[:,2:3,:,:]
                ycoord_ = -xcoord*shift[:, 1:2, :, :] + ycoord*(1.+shift[:, 3:4, :, :]) + shift[:,4:5,:,:]
                xcoord = xcoord_
                ycoord = ycoord_
                dim = 1.
                xs = torch.sin(xcoord*2*math.pi/dim)
                xs2 = torch.sin(xcoord*4*math.pi/dim)
                xs4 = torch.sin(xcoord*6*math.pi/dim)
                xc = torch.cos(xcoord*2*math.pi/dim)
                xc2 = torch.cos(xcoord*4*math.pi/dim)
                xc4 = torch.cos(xcoord*6*math.pi/dim)
                ys = torch.sin(ycoord*2*math.pi/dim)
                ys2 = torch.sin(ycoord*4*math.pi/dim)
                ys4 = torch.sin(ycoord*6*math.pi/dim)
                yc = torch.cos(ycoord*2*math.pi/dim)
                yc2 = torch.cos(ycoord*4*math.pi/dim)
                yc4 = torch.cos(ycoord*6*math.pi/dim)
                xcoord = torch.concatenate([xcoord, xs, xs2, xs4, xc, xc2, xc4], axis=1)
                ycoord = torch.concatenate([ycoord, ys, ys2, ys4, yc, yc2, yc4], axis=1)
                #print(x.shape, xcoord.shape, ycoord.shape)
                #x = torch.concatenate([x, xcoord.repeat(x.shape[0],1,x.shape[2],1), ycoord.repeat(x.shape[0],1,1,x.shape[3])], axis=1)
                x = torch.concatenate([x, xcoord, ycoord], axis=1)
                """
                x = torch.concatenate([x, self.coord_embeddings[j].repeat(x.shape[0],1,1,1)], axis=1)
                """
            if self.do_2x_up:
                if self.do_dense_up:
                    sh = x.shape
                    x = x.permute([0,2,3,1]).reshape([-1, sh[1]])
                    x = self.upconvs[2*j+0](x)
                    x = torch.nn.functional.gelu(x)
                    x = self.upconvs[2*j+1](x)
                    x = x.reshape([sh[0], sh[2], sh[3], -1]).permute([0,3,1,2])
                else:
                    x = self.upconvs[2*j+0](x)
                    x = torch.nn.functional.gelu(x)
                    x = self.upconvs[2*j+1](x)
            else:
                if self.do_dense_up:
                    sh = x.shape
                    x = x.permute([0,2,3,1]).reshape([-1, sh[1]])
                    x = self.upconvs[j](x)
                    x = x.reshape([sh[0], sh[2], sh[3], -1]).permute([0,3,1,2])
                else:
                    x = self.upconvs[j](x)
            if j != len(self.upconvs)-1:
                if self.do_ln_up:
                    x = self.uplns[j](x)
                x = torch.nn.functional.gelu(x)

        x = torch.concatenate([global_state.repeat(1,1,512,512), x], axis=1)
        x = torch.permute(x, [0,2,3,1])
        sh = x.shape
        x = x.reshape([-1, 8])
        x = self.final_dense(x)
        x = x.reshape([sh[0], sh[1], sh[2], 4]).permute(0,3,1,2)
        return x, preds

class AgeModel(nn.Module):
    def __init__(self, C, CC, D, conv_count, dense_count, do_attn, do_attn_2, pooling, softmax_out):
        print(f"C={C} CC={CC} D={D}")
        super().__init__()
        convs_face = []
        convs_body = []
        in_channels = 12
        out_channels = C
        self.do_attn_2 = do_attn_2
        W = 256
        H = 192
        for j in range(conv_count):
            convs_face.append(ConvAttnLayer(in_channels=in_channels, out_channels=out_channels, do_attn = do_attn)) # 256 -> 254 -> 127
            convs_body.append(ConvAttnLayer(in_channels=in_channels, out_channels=out_channels, do_attn = do_attn)) # 256 -> 254 -> 127
            in_channels = out_channels
            out_channels = min(out_channels*2, CC)
            W = (W-2) // 2
            H = (H-2) // 2

        self.convs_face = nn.ModuleList(convs_face)
        self.convs_body = nn.ModuleList(convs_body)

        # 256
        # 127
        # 62
        # 30
        # 14
        # 6   -> 4,4

        #print("W", W, "H", H)

        if  H - (H//2) + 1 >= 4:
            self.conv_final_face = nn.Conv2d(CC, CC//2, kernel_size=(W//2,W//2), padding='valid')
            self.conv_final_body = nn.Conv2d(CC, CC//2, kernel_size=(W//2,H//2), padding='valid')
            W = W - (W//2) + 1
            H = H - (H//2) + 1 # 8x8, 8x6

            self.conv_final_face2 = nn.Conv2d(CC//2, D, kernel_size=(W//2,W//2), padding='valid')
            self.conv_final_body2 = nn.Conv2d(CC//2, D, kernel_size=(H//2,W//2), padding='valid')
        else:
            self.conv_final_face = nn.Conv2d(CC, D, kernel_size=(W//2,W//2), padding='valid')
            self.conv_final_body = nn.Conv2d(CC, D, kernel_size=(W//2,H//2), padding='valid')

            self.conv_final_face2 = None
            self.conv_final_body2 = None

        # 8x8 -> 5x5
        # 8x6 -> 5x4

        dense = []
        in_channels = D*2
        if pooling==2:
            in_channels = (D-1)*2
        elif pooling==3:
            in_channels = D
        for j in range(dense_count):
            dense.append(nn.Linear(in_channels, (3 if softmax_out else 1) if j==dense_count-1 else D))
            in_channels = D
        self.dense = nn.ModuleList(dense)

        self.pooling = pooling
        self.softmax_out = softmax_out

    def forward(self, x):
        x = log_scale_hsv_2(x)

        face = x[:, :, :, :256]
        body = x[:, :, :, 256:]
        for j in range(len(self.convs_face)):
            #print(j, x.shape)
            face = self.convs_face[j](face)
            body = self.convs_body[j](body)
            #print(j, face.shape, body.shape)
        face = self.conv_final_face(face)
        body = self.conv_final_body(body)
        face = torch.nn.functional.gelu(face)
        body = torch.nn.functional.gelu(body)
        #print("out", face.shape, body.shape)
        if self.conv_final_face2 is not None:
            face = self.conv_final_face2(face)
            body = self.conv_final_body2(body)
            face = torch.nn.functional.gelu(face)
            body = torch.nn.functional.gelu(body)
            #print("out2", face.shape, body.shape)

        sh = face.shape
        face = face.reshape([sh[0], sh[1], -1])
        sh = body.shape
        body = body.reshape([sh[0], sh[1], -1])

        if self.pooling == 0:
            face = torch.mean(face, axis=2)
            body = torch.mean(body, axis=2)
        elif self.pooling == 1:
            face = torch.max(face, axis=2).values
            body = torch.max(body, axis=2).values
        elif self.pooling == 2:
            face = face[:,:-1,:] * face[:, -1:, :]
            body = body[:,:-1,:] * body[:, -1:, :]
            face = torch.max(face, axis=2).values
            body = torch.max(body, axis=2).values
        elif self.pooling == 3:
            C=face.shape[1]
            face_weight = torch.softmax(face[:,:C//2,:], dim=2)
            body_weight = torch.softmax(body[:,:C//2,:], dim=2)
            face = face[:,C//2:,:] * face_weight
            body = body[:,C//2:,:] * body_weight
            face = torch.sum(face, dim=2)
            body = torch.sum(body, dim=2)
            #face = torch.max(face, axis=2).values
            #body = torch.max(body, axis=2).values

        x = torch.concatenate([face, body], axis=1)
        #print(x.shape)
        W = x.shape[-1]
        batch = x.shape[0]

        #x = x.reshape([batch, -1])

        for j in range(len(self.dense)):
            x = self.dense[j](x)
            if j != len(self.dense)-1:
                x = torch.nn.functional.gelu(x)
        if self.softmax_out:
            x = torch.softmax(x, dim=1)
            x = x[:,1]*0.5 + x[:,2]
        else:
            x = 0.5 + 0.5*torch.tanh(x)
        #x = x[:,0,0]
        return x


def score_face(model, image, kps):
    cv.imshow("Aligner", image)
    image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
    kps_layer = np.zeros([256,256], dtype=np.float32)
    for x,y in kps:
        x = int(x)
        y = int(y)
        if x<0 or y<0 or x>=256 or y>=256:
            continue
        kps_layer[y,x] = 1.0
    kps_layer = torch.tensor(kps_layer, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to('cuda')
    data = torch.concatenate([image_tensor, kps_layer], axis=1)

    output = model(data)
    return max(0.0, output.item())

def blur_augment(data):
    rank_5 = [x for x in data if x[1]==5.0]
    rank_7 = [x for x in data if x[1]==7.0]

    # Sharpening bumps the score from 5 to 6
    for x in rank_5:
        im = x[0].astype(np.float32)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv.filter2D(im, -1, kernel)
        #padded = cv.copyMakeBorder(im, 1, 1, 1, 1, cv.BORDER_REFLECT)
        sharpened = np.maximum(sharpened, cv.erode(im, np.ones((3,3), dtype=np.float32)))
        sharpened = np.minimum(sharpened, cv.dilate(im, np.ones((3,3), dtype=np.float32)))
        data.append((sharpened, 6.0, x[2])) 

    # 7x7 blur drops the score from 7 to 5
    for x in rank_7:
        blurred = cv.blur(x[0], (7, 7))
        data.append((blurred, 5.0, x[2]))

    return data
        

def train_face_transformer(data, holdout):
    indexes = list(range(len(data[0])))
    np.random.shuffle(indexes)
    faces = data[0][indexes]
    properties = data[1][indexes]

    faces_h = holdout[0]
    properties_h = holdout[1]

    #holdout = data[-16:]
    #data = data[:-16]
    #model = FaceTransformer(do_attn=True, do_embed=True, do_ln_down=True, do_ln_up=True).to("cuda")

    for param in [(False, False, True, True, True, False), # Conv only
                  (True, False, True, True, True, False),  # Original attention (within pixel)
                  (False, True, True, True, True, False),  # New attention (all pixels)
                  (False, False, False, True, True, False), # Drop embedding
                  (False, False, True, False, True, False), # Drop layer-norm during down phase
                  (False, False, True, True, False, False), # Drop layer-norm during up phase
                  (False, False, True, True, True, True), # Use dense instead of conv on the way up (radically reduces #parameters)
                  ]:
        model = FaceTransformer(*param).to("cuda")
        total_params = 0
        for name, pp in model.named_parameters():
            if pp.requires_grad:
                num_params = pp.numel()
                total_params += num_params
                print(f"Name: {name}, Shape: {pp.shape}, Trainable: {pp.requires_grad}, Params: {num_params}")
        print(f"Total trainable parameters: {total_params}")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
        criterion = nn.MSELoss()
        model.train()

        #train_set = faces
        batch_size = 16
        #batch_count = train_set.shape[0] // batch_size
        print("Props variance:", [np.std(properties[:,x])**2 for x in range(3)])
        props_weight = 0.1
        for epoch in range(201):  # Number of epochs
            total_loss = 0.0
            acc_error_props = np.zeros([3],dtype=np.float32)
            t1 = time.time()
            for it in range(2):
                if it == 0:
                    work_set = faces
                    work_props = properties
                else:
                    work_set = faces_h
                    work_props = properties_h
                N = work_set.shape[0] - (work_set.shape[0] % batch_size)
                N = N // batch_size
                print(N, "batches")

                for i in range(0, N):
                    optimizer.zero_grad()
                    #if i==N:
                    #    input = holdout
                    #else:
                    input = work_set[i*batch_size : (i+1)*batch_size]
                    props = work_props[i*batch_size : (i+1)*batch_size]
                    true_faces = torch.tensor(input, dtype=torch.float32).to('cuda')
                    recon_faces, pred_props = model(true_faces)
                    #loss = criterion(output, faces)
                    error = recon_faces[:,:3,:,:] - true_faces[:,:3,:,:]
                    alpha = true_faces[:,3:,:,:]
                    loss = torch.sum((error*alpha)**2) / torch.sum(alpha)

                    error_props = torch.sum((pred_props - torch.tensor(props).to('cuda'))**2, axis=0)
                    acc_error_props += error_props.detach().cpu().numpy()
                    loss += torch.sum(error_props) * props_weight

                    if not (i % 32):
                        disp = recon_faces[0].permute(1, 2, 0).detach().cpu().numpy()
                        inp =  true_faces[0].permute([1, 2, 0]).cpu().numpy()
                        disp = np.concatenate([inp, disp], axis=1)
                        # disp_i = np.clip(disp*255.0, 0, 255).astype(np.uint8)
                        #print(disp[256,256], disp[256,256+512])
                        cv.imshow("Disp", cv.resize(disp_i, [disp.shape[1]*2,disp.shape[0]*2]))
                        cv.waitKey(500 if it==1 else 30)
                    #regularizer = (output-0.75) ** 2
                    #regularizer = torch.sum(regularizer) / batch_size
                    #regularizer = reg_lambda * torch.nn.functional.relu(0.01 - regularizer)

                    #regularizer = (10.0 * torch.nn.functional.relu(1.0-torch.var(output))) ** 2
                    #if (epoch<2 and not (i % 256)) or ((epoch%5)==0 and i==0):
                    #    print(i, output, train_set[1][i:i+16], loss.item(), torch.var(output).item())

                    #loss = loss.to(torch.bfloat16)
                    #regularizer = regularizer.to(torch.bfloat16)
                    if it==0:
                        loss += loss.item()
                        #regularizer_loss += regularizer.item()
                        #loss = loss+regularizer
                        total_loss += loss
                        loss.backward()
                        optimizer.step()
                #if not (epoch % 5):
                t = time.time() - t1
                print(f'Epoch {epoch}, Loss: {total_loss/N} in {t} s')
                acc_error_props /= N
                print("Properties prediction errors: %.6f %.6f %.6f" % (acc_error_props[0], acc_error_props[1], acc_error_props[2]))
            scheduler.step()
            #torch.save(model.state_dict(), 'face_transformer.pth')




def train_age_model(data, scores, data_h, scores_h):
    #np.random.shuffle(cpu_data)
    print("(Train) Mean age:", np.mean(scores), "variance:", np.std(scores)**2)
    print("(Eval) Mean age:", np.mean(scores_h), "variance:", np.std(scores_h)**2)
    data = torch.tensor(data, dtype=torch.float32)
    scores = torch.tensor(scores, dtype=torch.float32).to("cuda")
    data_h = torch.tensor(data_h, dtype=torch.float32)
    scores_h = torch.tensor(scores_h, dtype=torch.float32).to("cuda")

    """
    qual = np.array([x[-1] for x in cpu_data])
    qual_h = np.array([x[-1] for x in holdout])

    data = torch.zeros(len(cpu_data), 4, 256, 256+192, dtype=torch.float32)
    data_h = torch.zeros(len(holdout), 4, 256, 256+192, dtype=torch.float32)
    #bodies = torch.zeros(len(cpu_data), 4, 256, 192, dtype=torch.float32)
    for j, (face, body, score) in enumerate(cpu_data):
        data[j,:,:,:256] = torch.tensor(face, dtype=torch.float32).permute(2, 0, 1) / 255.0
        data[j,:,:,256:] = torch.tensor(body, dtype=torch.float32).permute(2, 0, 1) / 255.0
    for j, (face, body, score) in enumerate(holdout):
        data_h[j,:,:,:256] = torch.tensor(face, dtype=torch.float32).permute(2, 0, 1) / 255.0
        data_h[j,:,:,256:] = torch.tensor(body, dtype=torch.float32).permute(2, 0, 1) / 255.0

    scores = torch.tensor(qual, dtype=torch.float32).to('cuda')
    scores_h = torch.tensor(qual_h, dtype=torch.float32).to('cuda')
    """
    use_bf16 = True

    if use_bf16:
        scores = scores.to(torch.bfloat16)
        data = data.to(torch.bfloat16)
        scores_h = scores_h.to(torch.bfloat16)
        data_h = data_h.to(torch.bfloat16)

    #print(data.shape, scores.shape)

    # Each image is 256x256: 1 MB @ float32
    # We can afford to fit the whole training set (currently ~8000 images) into GPU memory (we have 24 GB of VRAM).
    batch_size = 16
    train_set = data, scores # data[:-len(data)//10], scores[:-len(data)//10]
    eval_set = data_h, scores_h #data[-len(data)//10:], scores[-len(data)//10:]
    #reg_lambda = 10.0

    for param in (
[4, 8, 32, 4, 3, False, False, 0, False], 
[4, 8, 32, 4, 3, False, False, 1, False], 
[4, 8, 32, 4, 3, False, False, 2, False], 
[4, 8, 32, 4, 3, False, False, 3, False], 
[4, 8, 32, 4, 3, False, False, 0, True], 

#        [4, 8, 32, 4, 3, False, False, 0],
#        [4, 8, 32, 4, 2, False, False, 0],
#        [4, 8, 32, 4, 4, False, False, 0],
#        [4, 16, 32, 4, 4, False, False, 0],
#        [8, 8, 32, 4, 3, False, False, 0],
#        [4, 8, 32, 5, 3, False, False, 0],
#        [4, 8, 32, 4, 3, False, False, 1],
#        [4, 8, 32, 4, 3, False, False, 2],
#        [4, 8, 32, 4, 3, False, False, 3],
#        [4, 8, 32, 4, 3, True, False, 0],
#        [4, 8, 32, 4, 3, False, True, 0],
        ):
            # 'data' is a list of tuples.
            # Each tuple is (image, score), where 'image' is a numpy array of (shape 128,128,3) and 'score' is a float (1 to 5).
            print(param)
            lr = 0.0003
            gamma = 0.98
            #for lr, gamma in [(0.003, 0.95), (0.001, 0.95), (0.0003, 0.95), (0.003, 0.99), (0.001, 0.99)]:
            model = AgeModel(*param).to('cuda')
            total_params = 0
            for name, pp in model.named_parameters():
                if pp.requires_grad:
                    num_params = pp.numel()
                    total_params += num_params
                    print(f"Name: {name}, Shape: {pp.shape}, Trainable: {pp.requires_grad}, Params: {num_params}")
            print(f"Total trainable parameters: {total_params}")

            try:
                model.load_state_dict(torch.load('age_model' + str(param) + '.pth'))
                print("Snapshot loaded")
            except:
                pass

            if use_bf16:
                model = model.to(torch.bfloat16)

            #print(list(model.parameters()))
            print(lr, gamma)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
            criterion = nn.MSELoss()
            model.train()

            tprev = time.time()

            reg_lambda = 0.0
            batch_count = train_set[0].shape[0] // batch_size
            eval_batch_count = eval_set[0].shape[0] // batch_size

            eval_loss = 0
            null_loss = 0
            #for image, score in eval_set:
            for i in range(0, eval_set[0].shape[0] - (eval_set[0].shape[0] % batch_size), batch_size):
                #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')

                output = model(eval_set[0][i:i+batch_size].to('cuda'))
                loss = criterion(output, eval_set[1][i:i+batch_size])
                eval_loss += loss.item()
                null_loss += criterion(torch.tensor([[4.0]*batch_size]).to('cuda'), eval_set[1][i:i+batch_size]).item()

            print(f'Initial loss: {eval_loss/eval_batch_count}, {null_loss/eval_batch_count}')

            for epoch in range(201):  # Number of epochs
                total_loss = 0.0
                regularizer_loss = 0.0
                #for image, score in train_set:
                for i in range(0, train_set[0].shape[0] - (train_set[0].shape[0] % batch_size), batch_size):
                    #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                    #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')

                    #check = train_set[0][i]
                    #print(check.shape)
                    #cv.imshow("Aligner", (check*255.).cpu().numpy().transpose((1,2,0)).astype(np.uint8)[:,:,:3])
                    #cv.waitKey(-1)

                    optimizer.zero_grad()
                    output = model(train_set[0][i:i+batch_size].to('cuda'))
                    loss = criterion(output, train_set[1][i:i+batch_size])
                    regularizer = (output-0.75) ** 2
                    regularizer = torch.sum(regularizer) / batch_size
                    regularizer = reg_lambda * torch.nn.functional.relu(0.01 - regularizer)

                    #regularizer = (10.0 * torch.nn.functional.relu(1.0-torch.var(output))) ** 2
                    #if (epoch<2 and not (i % 256)) or ((epoch%5)==0 and i==0):
                    #    print(i, output, train_set[1][i:i+16], loss.item(), torch.var(output).item())

                    #loss = loss.to(torch.bfloat16)
                    #regularizer = regularizer.to(torch.bfloat16)
                    total_loss += loss.item()
                    regularizer_loss += regularizer.item()
                    loss = loss+regularizer
                    loss.backward()
                    optimizer.step()
                scheduler.step()

                eval_loss = 0
                null_loss = 0
                #for image, score in eval_set:
                for i in range(0, eval_set[0].shape[0] - (eval_set[0].shape[0] % batch_size), batch_size):
                    #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                    #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')

                    output = model(eval_set[0][i:i+batch_size].to('cuda'))
                    loss = criterion(output, eval_set[1][i:i+batch_size])
                    eval_loss += loss.item()
                    null_loss += criterion(torch.tensor([[0.75]*batch_size]).to('cuda'), eval_set[1][i:i+batch_size]).item()

                if not (epoch % 5):
                    print(f'Epoch {epoch}, Loss: {total_loss/batch_count}, {regularizer_loss/batch_count}, {eval_loss/eval_batch_count}, {null_loss/eval_batch_count}', ("%.3f s elapsed" % (time.time()-tprev)) if epoch>0 else "")
                    tprev = time.time()
                    # Save trained model to a file.
                    if epoch>=5 and not (epoch % 5): # and total_loss/batch_count < 0.065 and eval_loss/eval_batch_count < 0.065:
                        torch.save(model.state_dict(), 'age_model' + str(param) + '.pth')

                #if epoch>=25 and total_loss/batch_count > 3.5:
                #    break

                #if total_loss/batch_count < 2.0: # the model actually predicts accuracy, we don't need regularizer any more (it won't run away to zero output from here)
                #    reg_lambda = 0.0


def random_flip(data):
    # data is [16, 4, 256, 256+192] - each batch element contains [256,256] and [256,192] images concatenated along last axis
    # We randomly flip (or don't flip) independently each of the two images
    """
    parts = (data[...,:256], data[...,256:])
    flip = torch.tensor(np.random.random([data.shape[0], 2]) > 0.5)
    part1 = torch.where(flip[:,0:1,None,None], torch.flip(parts[0], dims=[3]), parts[0])
    part2 = torch.where(flip[:,1:2,None,None], torch.flip(parts[1], dims=[3]), parts[1])
    return torch.concatenate([part1, part2], axis=3)
    """
    flip = torch.tensor(np.random.random([data.shape[0]]) > 0.5)
    return torch.where(flip[:,None,None,None], torch.flip(data, dims=[3]), data)


def train_model(cpu_data):
    blur_augment(cpu_data)
    np.random.shuffle(cpu_data)
    qual = np.array([x[1] for x in cpu_data])
    print("Mean quality:", np.mean(qual), "variance:", np.std(qual)**2)

    #data2 = []
    data = torch.zeros(len(cpu_data), 5, 256, 256, dtype=torch.float32) # 5 channels: RGBA + keypoints
    for j, (image, score, kps) in enumerate(cpu_data):
        kps_layer = np.zeros([256,256], dtype=np.float32)
        for x,y in kps:
            x = int(x)
            y = int(y)
            if x<0 or y<0 or x>=256 or y>=256:
                continue
            kps_layer[y,x] = 1.0
        image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0  # Normalize to [0, 1]
        kps_layer = torch.tensor(kps_layer, dtype=torch.float32)
        data[j, 0:4, ...] = image_tensor
        data[j, 4, ...] = kps_layer

        #data2.append(torch.concatenate([image_tensor, kps_layer], axis=1))

    scores = torch.tensor([entry[1] for entry in cpu_data], dtype=torch.float32).to('cuda')
    #data = torch.concatenate(data2, dim=0)

    use_bf16 = False

    # Enabling bf16 speeds things up somewhat (on my 7900XTX, I see 31 s / 5 epoch instead of 40 s / 5 epoch)

    if use_bf16:
        scores = scores.to(torch.bfloat16)
        data = data.to(torch.bfloat16)

    print(data.shape, scores.shape)

    # Each image is 256x256: 1 MB @ float32
    # We can afford to fit the whole training set (currently ~3000 images) into GPU memory (we have 24 GB of VRAM).
    batch_size = 16
    train_set = data[:-len(data)//10], scores[:-len(data)//10]
    eval_set = data[-len(data)//10:], scores[-len(data)//10:]
    #reg_lambda = 10.0

    for param in (
        #[8, 4, 2, False, False],
        #[8, 5, 2, False, False],
        #[8, 4, 2, True, False],
        #[8, 4, 2, False, True],
        #[16, 4, 2, False, False],
        [4, 4, 2, False, False, True],
        [4, 4, 2, True, False, True],
        [4, 4, 2, False, True, True],
        [4, 4, 1, False, False, True],
        [4, 4, 3, False, False, True]):
        # 'data' is a list of tuples.
        # Each tuple is (image, score), where 'image' is a numpy array of (shape 128,128,3) and 'score' is a float (1 to 5).
        print(param)
        for lr, gamma in [(0.003, 0.95), (0.001, 0.95), (0.0003, 0.95), (0.003, 0.99), (0.001, 0.99)]:
            model = QualityModel(*param).to('cuda')

            #try:
            #    model.load_state_dict(torch.load('quality_model' + str(param) + '.pth'))
            #    print("Snapshot loaded")
            #except:
            #    pass

            if use_bf16:
                model = model.to(torch.bfloat16)

            #print(list(model.parameters()))
            print(lr, gamma)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
            criterion = nn.MSELoss()
            model.train()

            tprev = time.time()

            reg_lambda = 10.0
            batch_count = train_set[0].shape[0] // batch_size
            eval_batch_count = eval_set[0].shape[0] // batch_size

            eval_loss = 0
            null_loss = 0
            #for image, score in eval_set:
            for i in range(0, eval_set[0].shape[0] - (eval_set[0].shape[0] % batch_size), batch_size):
                #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')

                output = model(eval_set[0][i:i+batch_size].to('cuda'))
                loss = criterion(output, eval_set[1][i:i+batch_size])
                eval_loss += loss.item()
                null_loss += criterion(torch.tensor([[4.0]*batch_size]).to('cuda'), eval_set[1][i:i+batch_size]).item()

            print(f'Initial loss: {eval_loss/eval_batch_count}, {null_loss/eval_batch_count}')

            for epoch in range(81):  # Number of epochs
                total_loss = 0.0
                regularizer_loss = 0.0
                #for image, score in train_set:
                for i in range(0, train_set[0].shape[0] - (train_set[0].shape[0] % batch_size), batch_size):
                    #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                    #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')
                    model_input = random_flip(train_set[0][i:i+batch_size])

                    optimizer.zero_grad()
                    output = model(train_set[0][i:i+batch_size].to('cuda'))
                    loss = criterion(output, train_set[1][i:i+batch_size])
                    regularizer = (output-3.9) ** 2
                    regularizer = torch.sum(regularizer) / batch_size
                    regularizer = reg_lambda * torch.nn.functional.relu(1.0 - regularizer)

                    #regularizer = (10.0 * torch.nn.functional.relu(1.0-torch.var(output))) ** 2
                    #if (epoch<2 and not (i % 256)) or ((epoch%5)==0 and i==0):
                    #    print(i, output, train_set[1][i:i+16], loss.item(), torch.var(output).item())

                    #loss = loss.to(torch.bfloat16)
                    #regularizer = regularizer.to(torch.bfloat16)
                    total_loss += loss.item()
                    regularizer_loss += regularizer.item()
                    loss = loss+regularizer
                    loss.backward()
                    optimizer.step()
                scheduler.step()

                eval_loss = 0
                null_loss = 0
                #for image, score in eval_set:
                for i in range(0, eval_set[0].shape[0] - (eval_set[0].shape[0] % batch_size), batch_size):
                    #image_tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to('cuda') / 255.0  # Normalize to [0, 1]
                    #score_tensor = torch.tensor([score], dtype=torch.float32).to('cuda')

                    output = model(eval_set[0][i:i+batch_size].to('cuda'))
                    loss = criterion(output, eval_set[1][i:i+batch_size])
                    eval_loss += loss.item()
                    null_loss += criterion(torch.tensor([[4.0]*batch_size]).to('cuda'), eval_set[1][i:i+batch_size]).item()

                if not (epoch % 5):
                    print(f'Epoch {epoch}, Loss: {total_loss/batch_count}, {regularizer_loss/batch_count}, {eval_loss/eval_batch_count}, {null_loss/eval_batch_count}', ("%.3f s elapsed" % (time.time()-tprev)) if epoch>0 else "")
                    tprev = time.time()
                    # Save trained model to a file.
                    if epoch>=5 and not (epoch % 5) and total_loss/batch_count < 0.6 and eval_loss/eval_batch_count < 0.6:
                        torch.save(model.state_dict(), 'quality_model' + str(param) + '.pth')

                if epoch>=25 and total_loss/batch_count > 3.5:
                    break

                if total_loss/batch_count < 2.0: # the model actually predicts accuracy, we don't need regularizer any more (it won't run away to zero output from here)
                    reg_lambda = 0.0



"""
                #partial_result = {}
                #boxes = []

                #gpu_im = torch.from_numpy(im).to(dev)

                #pp_img = detector.image_preprocess(im).to(dev)
                #img, _, _ = prep_frame(im, self.inp_dim)
                #orig_im = img
                #dim = im.shape[1], im.shape[0]

                if False:
                    img_w = im.shape[1]
                    img_h = im.shape[0]
                    w = detector.inp_dim
                    h = detector.inp_dim
                    new_w = int(img_w * min(w / img_w, h / img_h))
                    new_h = int(img_h * min(w / img_w, h / img_h))
                    resized_image = cv.resize(im, (new_w, new_h), interpolation=cv.INTER_CUBIC)

                    canvas = np.full((h, w, 3), 128)

                    canvas[(h - new_h) // 2:(h - new_h) // 2 + new_h, (w - new_w) // 2:(w - new_w) // 2 + new_w, :] = resized_image

                    im1 = canvas

                    #im1 = letterbox_image(im, (inp_dim, inp_dim))
                    im2 = im1[:, :, ::-1].transpose((2, 0, 1)).copy()
                    pp_img = torch.from_numpy(im2).float().div(255.0).unsqueeze(0)

                    cv.imshow("Aligner", (pp_img*256.).cpu().numpy()[0].transpose((1,2,0)).astype(np.uint8)[:,:,::-1])
                    cv.waitKey(-1)

                #img_w = im.shape[1]
                #img_h = im.shape[0]

                if False:
                    new_w = int(img_w * min(w / img_w, h / img_h))
                    new_h = int(img_h * min(w / img_w, h / img_h))

                    gpu_im2 = torch.flip(gpu_im.to(torch.float32), [-1]).permute(2,0,1).unsqueeze(0) / 255.0
                    resized_image = torch.nn.functional.interpolate(gpu_im2, size=(new_h, new_w), mode='bilinear', antialias=True)
                    resized_image = resized_image.clamp(min=0.0, max=1.0)

                    canvas[:, :, (h - new_h) // 2:(h - new_h) // 2 + new_h, (w - new_w) // 2:(w - new_w) // 2 + new_w] = resized_image[0]

                    pp_img = canvas
                    #cv.imshow("Aligner", (canvas*256.).cpu().numpy()[0].transpose((1,2,0)).astype(np.uint8)[:,:,::-1])
                    #cv.waitKey(-1)

                    orig_dim_list = np.array([[gpu_im.shape[1], gpu_im.shape[0], gpu_im.shape[1], gpu_im.shape[0]]], dtype=np.float32)
                    orig_dim_list = torch.from_numpy(orig_dim_list)
                    det_result = detector.images_detection(pp_img, orig_dim_list)

                    for d in det_result.cpu().numpy():
                        #if d[0]<0.5:
                        if d[5]<0.5:
                            continue
                        box = d[1:5]
                        bw = box[2]-box[0]
                        bh = box[3]-box[1]
                        if bw<=min_permitted_size[0] or bh<=min_permitted_size[1]:
                            continue

                        v.append([int(x) for x in box])


                                        #if False:
                    #    sh1, sh2 = get_sharpness(im[head_box[2]:head_box[3], head_box[0]:head_box[1]], d=4)
                    #    if sh1<0.5 or sh2<0.5:
                    #        continue
                    #else:
                    #    sh1, sh2 = get_sharpness(im[head_box[2]:head_box[3], head_box[0]:head_box[1]], d=4)
                    #    print("Sharpness:", sh1, sh2)

    #                for d in range(2,10):
    #                    print("d=", d)
    #                    sh1, sh2 = get_sharpness(image[head_box[2]:head_box[3], head_box[0]:head_box[1]], d)

                    cv.imshow("Aligner", cv.resize(image[head_box[2]:head_box[3], head_box[0]:head_box[1]], (2*(head_box[1]-head_box[0]), 2*(head_box[3]-head_box[2]))))
                    cv.waitKey(-1)
                    blurred_image = cv.blur(image, (3,3), 0)
                    cv.imshow("Aligner", cv.resize(blurred_image[head_box[2]:head_box[3], head_box[0]:head_box[1]], (2*(head_box[1]-head_box[0]), 2*(head_box[3]-head_box[2]))))
                    cv.waitKey(-1)
                    motion_blur_kernel = np.array([
                        [0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)/5.


                    motion_blurred_image = cv.filter2D(image, -1, motion_blur_kernel)
                    cv.imshow("Aligner", cv.resize(motion_blurred_image[head_box[2]:head_box[3], head_box[0]:head_box[1]], (2*(head_box[1]-head_box[0]), 2*(head_box[3]-head_box[2]))))
                    cv.waitKey(-1)

                    for d in range(2,10):
                        print("d=", d)
                        sh1, sh2 = get_sharpness(image[head_box[2]:head_box[3], head_box[0]:head_box[1]], d)
                        print("Sharpness: %.4f %.4f" % (sh1, sh2))

                        sh1_, sh2_ = get_sharpness(blurred_image[head_box[2]:head_box[3], head_box[0]:head_box[1]], d)
                        print("Sharpness (blurred): %.4f %.4f" % (sh1_, sh2_))

                        sh1_, sh2_ = get_sharpness(motion_blurred_image[head_box[2]:head_box[3], head_box[0]:head_box[1]], d)
                        print("Sharpness (motion-blurred): %.4f %.4f" % (sh1_, sh2_))

                    #if annotate:
                    #    #print(box, annotated_image.shape)
                    #    draw_bounding_box(annotated_image, (box[0],box[2],box[1],box[3]))
                    #    draw_bounding_box(annotated_image, head_box, color=(0,255,0))

    def face_ratio_analysis(self):
        if 'menton' in self.keypoints and 'eye_outer_l' in self.keypoints and 'eye_outer_r' in self.keypoints:
            vl = vector(self.keypoints["menton"], self.keypoints["eye_outer_l"])
            vr = vector(self.keypoints["menton"], self.keypoints["eye_outer_r"])
            vn = vector(self.keypoints["menton"], self.keypoints["nose_tip"])
            ve = vl*0.5+vr*0.5

            #face_scale.append(np.linalg.norm(ve))
            face_turn_angle = angle(vn, vl) + angle(vn, vr)
            face_mask = (1 if 'eye_l' in self.keypoints else 0) + (2 if 'eye_r' in self.keypoints else 0) + (4 if 'ear_l' in self.keypoints else 0) + (8 if 'ear_r' in self.keypoints else 0)
            #print(face_mask)
            if 'nose_tip' in self.keypoints: # and (('eye_l' in self.keypoints and 'ear_l' in self.keypoints) or ('eye_r' in self.keypoints and 'ear_r' in self.keypoints)):
                r1 = None
                r2 = None
                r3 = None

                if face_mask == 15: #all ([x in self.keypoints for x in ('eye_l', 'eye_r', 'ear_l', 'ear_r')]):

                    # Scenario 1: mild turn. Vectors eye_l -> ear_l and eye_r -> ear_r point in opposite directions. Use ratio of their lengths.
                    # Scenario 2: severe turn. Both vectors point in the same direction. One of the ears is not really visible, and the model is guessing.

                    mid_eye = (self.keypoints['eye_l'][0]+self.keypoints['eye_r'][0])/2.0, (self.keypoints['eye_l'][1]+self.keypoints['eye_r'][1])/2.0
                    vel = self.vec('eye_l', 'ear_l')
                    ver = self.vec('eye_r', 'ear_r')
                    vnm = self.vec('nose_tip', mid_eye)
                    if vel[0]*ver[0]+vel[1]*ver[1]<0: # scenario 1
                        r1 = np.linalg.norm(vel)/np.linalg.norm(ver)
                    else:
                        if np.linalg.norm(vel) > np.linalg.norm(ver):
                            cross = vel[0]*vnm[1] - vel[1]*vnm[0]
                        else:
                            cross = ver[0]*vnm[1] - ver[1]*vnm[0]
                        print("scenario 2", cross, "true angle", face_turn_angle) 

                if abs(face_turn_angle) > 1.5:
                    print("ERROR: impossible face_turn_angle")

                if (face_mask & 3) == 3:
                    mid_eye = (self.keypoints['eye_l'][0]+self.keypoints['eye_r'][0])/2.0, (self.keypoints['eye_l'][1]+self.keypoints['eye_r'][1])/2.0
                    vnm = self.vec('nose_tip', mid_eye)

                    dee = self.dist('eye_l', 'eye_r')
                    dl = None
                    dr = None
                    r2_l = None
                    r2_r = None

                    if 'ear_l' in self.keypoints:
                        dl = self.dist('eye_l', 'ear_l')
                        r2_l = -0.8*(dee / dl - 1) + 0.2

                    if 'ear_r' in self.keypoints:
                        dr = self.dist('eye_r', 'ear_r')
                        r2_r = 0.8*(dee / dr - 1) - 0.2

                    if dr is None:
                        side = 0
                    elif dl is None:
                        side = 1
                    else:
                        side = (0 if dl-dr>0 else 1)

                    if (dl is not None) and (dr is not None):
                        vel = self.vec('eye_l', 'ear_l')
                        ver = self.vec('eye_r', 'ear_r')
                        if vel[0]*ver[0]+vel[1]*ver[1]>=0:
                            if np.linalg.norm(vel) > np.linalg.norm(ver):
                                cross = vel[0]*vnm[1] - vel[1]*vnm[0]
                            else:
                                cross = ver[0]*vnm[1] - ver[1]*vnm[0]
                            side = (0 if cross<0 else 1)
                            #face_turn_angle = -0.7 if cross>0 else 0.7

                    print(face_turn_angle, r2_l, r2_r, side)


                    #mid_eye = (self.keypoints['eye_l'][0]+self.keypoints['eye_r'][0])/2.0, (self.keypoints['eye_l'][1]+self.keypoints['eye_r'][1])/2.0
                    if face_mask == 7: #if 'ear_l' in self.keypoints:
                        r2 = -0.8*(dee / dl - 1)
                        print("Estimated face turn angle", face_turn_angle, "Core face ratio", -0.8*r2)
                    elif face_mask == 11:
                        r2 = self.dist('eye_l','eye_r') / self.dist('eye_r', 'ear_r') - 1
                        print("Estimated face turn angle", face_turn_angle, "Core face ratio", 0.8*r2)
                    else:
                        vel = self.vec('eye_l', 'ear_l')
                        ver = self.vec('eye_r', 'ear_r')
                        dl = np.linalg.norm(vel)
                        dr = np.linalg.norm(ver)

                        #dl = self.dist('eye_l', 'ear_l')
                        #dr = self.dist('eye_r', 'ear_r')
                        # if dl<dr, face_turn_angle is negative (face turned left). 
                        r_left = - (dee / dl - 1)
                        r_right = dee / dr - 1
                        print("Estimated face turn angle", face_turn_angle, "Core face ratio", 0.8 * (r_left if dl<dr else r_right))

                    #print(r2)

                    #vl = vector(self.keypoints["nose_tip"], self.keypoints["eye_l"])
                    #vr = vector(self.keypoints["nose_tip"], self.keypoints["eye_r"])
                    #ve = vl*0.5+vr*0.5

                #if ('eye_l' in self.keypoints and 'ear_l' in self.keypoints):
                #    r1 = self.dist('nose_tip', 'eye_l') / self.dist('nose_tip', 'ear_l')
                #if ('eye_r' in self.keypoints and 'ear_r' in self.keypoints):
                #    r2 = self.dist('nose_tip', 'eye_r') / self.dist('nose_tip', 'ear_r')
                #if ('eye_l' in self.keypoints and 'eye_r' in self.keypoints):
                #if (face_mask & 3) == 3:
                #    r3 = self.dist('nose_tip', 'eye_l') / self.dist('nose_tip', 'eye_r')
                #print("Estimated face turn angle", face_turn_angle, "Core face ratios", r1, r2, r3)

"""