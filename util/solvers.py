import math
import autograd
from autograd import numpy as np
from .vmath import *
import time
import scipy

#  This minimizes the prediction error as a function of global coordinates of a single keypoint, given a set of cameras and corresponding pixel observations:
# 	best_point_solver: R^3 -> R
#  Internally, the prediction error is sum {Q_i(x) / P_i(x)^2} where P_i, Qi are a linear and a quadratic function of x respectively, 
#  and x is an unknown 3-vector.
class best_point_solver:
    def __init__(self, sensor, cameras, pixels): 
        self.sensor = sensor
        #print(cameras, pixels)
        #exit(0)
        #self.func_poly_lhs = np.zeros([len(cameras), 4, 4], dtype=float)
        #self.grad_poly_lhs = np.zeros([len(cameras), 3, 4, 4], dtype=float)
        #self.poly_rhs = np.zeros([len(cameras), 4], dtype=float)
        mult = 1. #/len(cameras)
        v_pos = np.array([c[0] for c in cameras])
        vfc = np.array([c[2] for c in cameras])
        v_rot = v_rot3d_matrix(np.array([c[1] for  c in cameras]))
        vdim = np.array([c[3] for c in cameras])

        v_t2b = np.einsum('ij,ijk->ik', v_pos, np.transpose(v_rot,[0,2,1]))
        pixels = np.array(pixels)
        if pixels.shape[1]==3:
            self.weights = pixels[:,2]
        else:
            self.weights = None
        vt2 = np.concatenate([v_rot, -v_t2b[:,:,None]], axis=2)
        self.poly_rhs = vt2[:,2,:]
        vXY = vdim/2.-pixels[:,:2]
        vZ = vfc[:,None]*(self.sensor[0]/2.)
        #self.poly_rhs[i] = t22
        vlhs_1 = vt2[:,2,:]*vXY[:,0:1] - vt2[:,0,:]*vZ
        vlhs_2 = vt2[:,2,:]*vXY[:,1:2] + vt2[:,1,:]*vZ
        self.func_poly_lhs = vlhs_1[:,:,None]*vlhs_1[:,None,:] + vlhs_2[:,:,None]*vlhs_2[:,None,:]
        vrhs_1 = vZ[:,:,None]*(vt2[:,0:1,:] * v_rot[:,2,:,None] - vt2[:,2:3,:]*v_rot[:,0,:,None]) # [3,4]
        vrhs_2 = vZ[:,:,None]*(vt2[:,2:3,:] * v_rot[:,1,:,None] - vt2[:,1:2,:]*v_rot[:,2,:,None]) # [3,4]
        self.grad_poly_lhs = vrhs_1[:,:,:,None] * vlhs_1[:,None,None,:] +  vrhs_2[:,:,:,None] * vlhs_2[:,None,None,:]
        self.func_poly_lhs *= mult
        self.grad_poly_lhs *= mult*2.

    def eval(self, x, debug=False):
        s = 0
        x = np.array([x[0],x[1],x[2],1.])
        lhs = np.dot(self.func_poly_lhs @ x, x)
        rhs = np.dot(self.poly_rhs, x)
        s = lhs/(rhs**2)
        #if np.sum(s)<0:
        #    print(s)
        if debug:
            print(s)
            print(self.weights)
            print(s*self.weights)
        if self.weights is not None:
            s *= self.weights
        s = np.sum(s)
        return s

    def eval_grad(self, x):
        s = np.zeros([3],dtype=float)
        x = np.array([x[0],x[1],x[2],1.])
        lhs = np.dot(np.dot(self.grad_poly_lhs, x), x)
        rhs = np.dot(self.poly_rhs, x)[:,None]
        s = lhs/(rhs**3)
        if self.weights is not None:
            s *= self.weights[:,None]
        s = np.sum(s, axis=0)
        return s


def best_point_solver_self_check():
    cameras = [[np.array([-9.96998217, 16.57259744, 18.04351276]), np.array([-0.75354168, -0.35645865,  0.17918816]), 16.666666666666668, [4016, 6016]],
               [np.array([20.77529114,  2.59688346,  0.30650023]), np.array([-0.15323129,  1.54113262,  0.01280382]), 5.833333333333333, [4016, 6016]],
               [np.array([ 1.13972458, 14.48148484, 19.94101991]), np.array([-0.61825098,  0.00670287, -0.06984735]), 16.666666666666668, [6016, 4016]],
               [np.array([ 6.3784329 , 11.66443073, 23.39763532]), np.array([-0.48312151,  0.16954189, -0.20862547]), 16.666666666666668, [4016, 6016]],
               [np.array([14.43311843,  3.73806963, 19.78822124]), np.array([-0.30162979,  0.57655026, -0.28259473]), 11.11111111111111, [6016, 4016]]]
    pixels = [[2843.125, 1732.75], [1969.875, 1822.0], [3599.125, 1285.25], [2799.875, 2260.75], [3416.5, 1477.0]]
    
    t1=time.time()
    bp = best_point_solver([5184,3156], cameras, pixels)
    for it in range(10):
        startpos = np.random.rand(3)*2-1
        #print("Startpos", startpos
        #startpos = np.array([ 0.35287591, -0.03818247, -0.70282588])
        val = bp.eval(startpos)
        grad = bp.eval_grad(startpos)
        eps=1e-7
        for k in range(3):
            pos2 = [0,0,0]
            pos2[k] = eps
            val2 = bp.eval(startpos+pos2)
            grad_est = (val2-val)/eps
            #print(k, grad_est, grad[k]/grad_est-1.)
            if abs(grad[k]/grad_est-1.)>1e-4:
                print("best_point_solver_self_check FAIL")
                exit(0)
    t2=time.time()
    print("best_point_solver_self_check PASS in %.3f ms" % ((t2-t1)*1000.))
best_point_solver_self_check()
#exit(0)


def rotation_cue_penalty(cue, rot_j, tol = 0.8, lm = 1e6):
    if cue is None:
        return 0.0
    r = rot3d_matrix(rot_j)
    re = np.array([np.dot(cue[j], r[j]) for j in range(3)])
    errors = np.maximum(0.0, tol - re)
    return np.sum(errors)*lm


def rotation_cue_penalty_grad(cue, rot_j, tol = 0.8, lm = 1e6):
    if cue is None:
        return np.zeros([3],dtype=float)
    r, rg = rot3d_matrix_grad(rot_j)
    re = np.array([np.dot(r[j], cue[j]) for j in range(3)])
    g = np.einsum("ij,ikj->k", (tol - re > 0).astype(float)[:,None] * cue, rg)  * -lm
    return g

def rotation_q_cue_penalty(cue, rot_j, tol = 0.8, lm = 1e6):
    if cue is None:
        return 0.0
    r = rot3d_q_matrix(rot_j)
    re = np.array([np.dot(cue[j], r[j]) for j in range(3)])
    errors = np.maximum(0.0, tol - re)
    return np.sum(errors)*lm

def rotation_q_cue_penalty_grad(cue, rot_j, tol = 0.8, lm = 1e6):
    if cue is None:
        return np.zeros([4],dtype=float)
    r, rg = rot3d_q_matrix_grad(rot_j)
    re = np.array([np.dot(r[j], cue[j]) for j in range(3)])
    g = np.einsum("ij,kij->k", (tol - re > 0).astype(float)[:,None] * cue, rg)  * -lm
    return g

# This is used to optimize parameters (rotation and position) of a single camera, given a set of known pixel observations
# and corresponding keypoint locations.
# It is complementary to best_point_solver:
#  best_point_solver optimizes keypoints for a fixed camera, and single_frame_optimizer optimizes a camera for fixed keypoints
class single_frame_optimizer:
    def __init__(self):
        self.grad_count = 0
        self.eval_count = 0
        self.rot_est = None
        #self.transp = [0,1,2]
    def gradient(self, vars):
        self.grad_count += 1
        N = self.pixels.shape[0]
        pos_j = vars[0:3]
        rot_j = vars[3:6]
        r, rg = rot3d_matrix_grad(rot_j)
        t1 = np.matmul(self.pixels[:,0:3], r.T) 
        t1_grad_rot = np.matmul(self.pixels[:,0:3], np.transpose(rg, [0,2,1])).transpose([1,0,2]) # [N,3,3]; check permutation

        t1_grad_pos = -np.repeat(np.eye(3)[None,:,:], N, axis=0)
        t1_grad = np.concatenate([t1_grad_pos, t1_grad_rot], axis=2)

        t1 = t1-pos_j[None,:]
        pixels = self.pixels[:,3:5]

        side_penalties = (t1[:,2]>0).astype(float) * 1e8
        t2 = t1[:,:2]/t1[:,2:3]

        t2_grad = t1_grad[:,:2,:]/t1[:,2:3,None] - t1_grad[:,2:3,:]*t1[:,:2,None]/t1[:,2:3,None]**2

        t2 *= self.pixel_scale[None,:]
        t2_grad *= self.pixel_scale[None,:,None]
        grad = 2*(t2-pixels)[:,:,None]*t2_grad*self.weights[:,None,None]
        grad = np.sum(grad, axis=1)
        grad = np.sum(grad, axis=0)
        return grad

    def evaluate(self, vars, debug=False):

        #if self.rot_est is not None:
        #    print("ERROR: single_frame_optimizer.evaluate() does not support rot_est")
        #    exit(0)
        self.eval_count += 1
        pos_j = vars[0:3].copy()
        rot_j = vars[3:6].copy()
        #true_pos = rotate3_inv(pos_j, rot_j)

        t1 = np.matmul(self.pixels[:,0:3], rot3d_matrix(rot_j).T) - pos_j[None,:]
        pixels = self.pixels[:,3:5]

        side_penalties = (t1[:,2]>0).astype(float) * 1e8
        t2 = t1[:,:2]/t1[:,2:3]
        t2 *= self.pixel_scale[None,:]
        row_data = self.weights[:,None]*((t2-pixels)**2) + side_penalties[:,None]
        result = np.sum(row_data)
        if self.rot_est is not None:
            assert self.rot_est.shape == (3,3)
            r = rot3d_matrix(rot_j)
            re = np.array([np.dot(self.rot_est[j], r[j]) for j in range(3)])
            #errors = np.array([np.dot(rot_est[j], r[j]) for j in range(3)])
            errors = np.maximum(0.0, self.rot_est_tol - re)
            result += np.sum(errors)*self.rot_est_lambda

        if debug:
            #print("unrotated points", self.pixels[:,0:3])
            #print("camera", pos_j)
            #print("rotated points", t1)
            #print("projected points", t2)
            #print(t2)
            #print(t2-pixels)
            print(vars)
            print(self.pixels)
            print(t2)
            print(self.weights[:]*np.sum((t2-pixels)**2, axis=1))
            #for k in range(self.pixels.shape[0]):
            #    print(k, t2[k], pixels[k], np.sum(self.weights[k,None]*(t2[k]-pixels[k])**2))
            if self.rot_est is not None:
                print("Basis estimate", self.rot_est)
                print("Actual basis", r)
                print("Errors", errors*self.rot_est_lambda)
            #print(np.sum(self.weights[:,None]*(t2-pixels)**2, axis=1))
            #print(np.sum(self.weights[:,None]*(t2-pixels)**2))
            #print(self.pixels[0,0:3])
            #print(t2[0])
            #print(pixels[0])
            #print(self.weights[0], np.sum((t2[0]-pixels[0])**2))
        return result, row_data #np.sum(self.weights[:,None]*((t2-pixels)**2)) + np.sum(side_penalties) #+ (1e8 if (self.front_only and true_pos[2]<0) else 0)

    def eval_and_grad(self, vars):
        self.grad_count += 1
        N = self.pixels.shape[0]
        pos_j = vars[0:3].copy()
        rot_j = vars[3:6].copy()
        r, rg = rot3d_matrix_grad(rot_j)
        t1 = np.matmul(self.pixels[:,0:3], r.T) 
        t1_grad_rot = np.matmul(self.pixels[:,0:3], np.transpose(rg, [0,2,1])).transpose([1,0,2]) # [N,3,3]; check permutation

        t1_grad_pos = -np.repeat(np.eye(3)[None,:,:], N, axis=0)
        t1_grad = np.concatenate([t1_grad_pos, t1_grad_rot], axis=2)

        t1 = t1-pos_j[None,:]
        pixels = self.pixels[:,3:5]

        side_penalties = (t1[:,2]>0).astype(float) * 1e8
        t2 = t1[:,:2]/t1[:,2:3]

        t2_grad = t1_grad[:,:2,:]/t1[:,2:3,None] - t1_grad[:,2:3,:]*t1[:,:2,None]/t1[:,2:3,None]**2

        t2 *= self.pixel_scale[None,:]
        t2_grad *= self.pixel_scale[None,:,None]

        ev = (t2-pixels)**2
        grad = 2*(t2-pixels)[:,:,None]*t2_grad*self.weights[:,None,None]
        grad = np.sum(grad, axis=1)
        grad = np.sum(grad, axis=0)
        ev = np.sum(ev)
        if self.rot_est is not None:
            assert self.rot_est.shape == (3,3)
            re = np.array([np.dot(self.rot_est[j], r[j]) for j in range(3)])
            #errors = np.array([np.dot(rot_est[j], r[j]) for j in range(3)])
            errors = np.maximum(0.0, self.rot_est_tol - re)
            ev += np.sum(errors)*self.rot_est_lambda
            #print("rot_est errors", errors)

            g = np.einsum("ij,ikj->k", (self.rot_est_tol - re > 0).astype(float)[:,None] * self.rot_est, rg)  * -self.rot_est_lambda

            grad[3:] += g
        return ev, grad


class single_frame_optimizer_alt:
    def __init__(self):
        self.grad_count = 0
        self.eval_count = 0
        self.rot_est = None

    def evaluate(self, vars, debug=False):
        self.eval_count += 1
        pos_j = vars[0:3]
        rot_j = vars[3:6]
        #true_pos = rotate3_inv(pos_j, rot_j)

        t1 = np.matmul(self.pixels[:,0:3], rot3d_matrix(rot_j).T) - pos_j[None,:]
        pixels = self.pixels[:,3:5]

        #pp = [pixel[:,0]-dim[0]*0.5, pixel[:,1]-dim[1]*0.5] # np.array(pixel) - np.array(dim)*0.5
        fc = self.pixel_scale[:,None]
        pp = [pixels[:,0]/self.pixel_scale[0], pixels[:,1]/self.pixel_scale[1], -np.ones([pixels.shape[0]],dtype=np.float32)]

        #t2 = t1[:,:2]/t1[:,2:3]
        #t2 *= fc*(sensor[0]/2.)
        t2 = np.stack([t1[:,0], -t1[:,1], t1[:,2]],axis=1) / np.linalg.norm(t1, axis=1)[:,None]
        pp = np.stack(pp, axis=1)
        pp /= np.linalg.norm(pp, axis=1)[:,None]
        dot = np.maximum(np.minimum(np.sum(t2 * pp, axis=1), 1.0), -1.0)
        angle = np.arccos(dot) * (fc)
        row_data = angle**2
        #print(t2, pp, old_error, new_error, np.sum(old_error), np.sum(new_error))
        #exit(0)
        #return np.sum(new_error)

        #side_penalties = (t1[:,2]>0).astype(float) * 1e8
        #t2 = t1[:,:2]/t1[:,2:3]
        #t2 *= self.pixel_scale[None,:]

        #row_data = self.weights[:,None]*((t2-pixels)**2) + side_penalties[:,None]
        result = np.sum(row_data)
        return result, row_data


def single_frame_optimizer_self_test():
    sp = single_frame_optimizer()
    sp.front_only = False
    sp.rot_est = None
    sp.rot_est_lambda = 10000000.
    sp.rot_est_tol = 0.8

    sp.pixels = np.array([[ 1.53984518e+00,  4.19253287e-01, -2.21803773e+00,  1.11800000e+03,  1.12750000e+02],
                          [ 1.00000003e+00,  9.62726008e-01, -5.92725624e-01,  1.11137500e+03,  5.18750000e+01],
                          [ 3.77934367e-15,  2.29031586e-01,  3.65953891e-01,  1.05462500e+03,  2.48750000e+01],])
    sp.weights=np.array([1.,         0.27722263, 1.])
    sp.dim = np.array([4080., 3060.])
    sp.pixel_scale = np.array([-2606.66666667,  2606.66666667])

    state = np.array([-3.27720713, -0.28975953,  7.86629764, -3.38121028, -4.20485347, -6.67394497])
    #np.random.uniform(-10,10,6)
    val = sp.evaluate(state)[0]
    _, grad = sp.eval_and_grad(state)
    for i in range(6):
        state2 = state.copy()
        eps = 1e-6
        state2[i] += eps
        val2 = sp.evaluate(state2)[0]
        grad_est = (val2-val)/eps
        print("single_frame_optimizer_self_test", i, grad[i], grad_est, grad[i]/grad_est-1.)
        #if abs(grad[i]/grad_est-1.)>1e-4:
        #    print("single_frame_optimizer_self_test FAIL")
        #    exit(0)

    def scaled_grad(x):
        x = sp.eval_and_grad(x)
        return x[0]*0.001, x[1]*0.001
    """
    result = scipy.optimize.minimize(scaled_grad,
            state,
            method='BFGS', 
            jac=True)
    print(result)
    """

#single_frame_optimizer_self_test()
#exit(0)

def project(pos, vrot, flip, fc, dim, kp, sensor):
    pos = pos.copy()
    vrot = vrot.copy()
    if flip:
        pos[0]*=-1
        vrot[1]*=-1
        vrot[2]*=-1

    t1 = np.matmul(kp, rot3d_matrix(vrot).T) - pos
    #pixel = [pixel[0]-dim[0]*0.5, pixel[1]-dim[1]*0.5] # np.array(pixel) - np.array(dim)*0.5

    t2 = t1[:2]/t1[2:3]
    t2[0] *= -fc*(sensor[0]/2.)
    t2[1] *= fc*(sensor[0]/2.)
    return t2 + np.array(dim)*0.5
    #return (t2[0]-pixel[0])**2 + (t2[1]-pixel[1])**2


# returns a projection error for a single keypoint and a single camera.
# The return value will match return values of single_frame_optimizer and best_point_solver.
def direct_projection_error(pos, vrot, flip, fc, dim, pixel, kp, sensor):
    proj_pixel = project(pos, vrot, flip, fc, dim, kp, sensor)
    return (proj_pixel[0]-pixel[0])**2 + (proj_pixel[1]-pixel[1])**2
    """
    #print(pos, vrot)
    #print(pos, vrot, flip, fc, dim, pixel, kp)
    #exit(0)
    pos = pos.copy()
    vrot = vrot.copy()
    if flip:
        pos[0]*=-1
        vrot[1]*=-1
        vrot[2]*=-1

    t1 = np.matmul(kp, rot3d_matrix(vrot).T) - pos
    pixel = [pixel[0]-dim[0]*0.5, pixel[1]-dim[1]*0.5] # np.array(pixel) - np.array(dim)*0.5

    t2 = t1[:2]/t1[2:3]
    t2[0] *= -fc*(sensor[0]/2.)
    t2[1] *= fc*(sensor[0]/2.)
    return (t2[0]-pixel[0])**2 + (t2[1]-pixel[1])**2
    """

def v_direct_projection_error(pos, vrot, flip, fc, dim, pixel, kp, sensor):
    #pos = pos.copy()
    #vrot = vrot.copy()
    if flip:
        pos = np.array([-pos[0], pos[1], pos[2]])
        vrot = np.array([vrot[0], -vrot[1], -vrot[2]])

        #pos[0]*=-1
        #vrot[1]*=-1
        #vrot[2]*=-1

    t1 = np.matmul(kp, rot3d_matrix(vrot).T) - pos[None,:]
    pp = [pixel[:,0]-dim[0]*0.5, pixel[:,1]-dim[1]*0.5] # np.array(pixel) - np.array(dim)*0.5
    t2 = t1[:,:2]/t1[:,2:3]
    t2 *= fc*(sensor[0]/2.)
    t2 = np.stack([-t2[:,0],t2[:,1]],axis=1)
    #t2[:,0] *= -fc*(sensor[0]/2.)
    #t2[:,1] *= fc*(sensor[0]/2.)

    if len(pixel[0])==3:
        return np.sum(((t2[:,0]-pp[0])**2 + (t2[:,1]-pp[1])**2) * pixel[:,2])
    else:
        return np.sum((t2[:,0]-pp[0])**2 + (t2[:,1]-pp[1])**2)

def v_direct_projection_error_alt(pos, vrot, flip, fc, dim, pixel, kp, sensor):
    if flip:
        pos = np.array([-pos[0], pos[1], pos[2]])
        vrot = np.array([vrot[0], -vrot[1], -vrot[2]])

    t1 = np.matmul(kp, rot3d_matrix(vrot).T) - pos[None,:]

    fc *= (sensor[0]/2.)
    pp = [(pixel[:,0]-dim[0]*0.5)/fc, (pixel[:,1]-dim[1]*0.5)/fc, -np.ones([len(pixel)],dtype=np.float32)]
    #pp = [pixel[:,0]-dim[0]*0.5, pixel[:,1]-dim[1]*0.5] 


    pp_old = [pixel[:,0]-dim[0]*0.5, pixel[:,1]-dim[1]*0.5] # np.array(pixel) - np.array(dim)*0.5
    t2_old = t1[:,:2]/t1[:,2:3]
    t2_old *= fc
    t2_old = np.stack([-t2_old[:,0],t2_old[:,1]],axis=1)
    #t2[:,0] *= -fc*(sensor[0]/2.)
    #t2[:,1] *= fc*(sensor[0]/2.)

    old_error = (t2_old[:,0]-pp_old[0])**2 + (t2_old[:,1]-pp_old[1])**2

    #t2 = t1[:,:2]/t1[:,2:3]
    #t2 *= fc*(sensor[0]/2.)
    t2 = np.stack([t1[:,0], -t1[:,1], t1[:,2]],axis=1) / np.linalg.norm(t1, axis=1)[:,None]
    pp = np.stack(pp, axis=1)
    pp /= np.linalg.norm(pp, axis=1)[:,None]
    dot = np.maximum(np.minimum(np.sum(t2 * pp, axis=1), 1.0), -1.0)
    angle = np.arccos(dot) * (fc)
    new_error = angle**2
    #print(t2, pp, old_error, new_error, np.sum(old_error), np.sum(new_error))
    #exit(0)
    return np.sum(new_error)

    """
    if len(pixel[0])==3:
        return np.sum(((t2[:,0]-pp[0])**2 + (t2[:,1]-pp[1])**2) * pixel[:,2])
    else:
        return np.sum((t2[:,0]-pp[0])**2 + (t2[:,1]-pp[1])**2)
    """




def direct_projection_error_q(pos, vrot, flip, fc, dim, pixel, kp, sensor):
        #print(pos, vrot)
        pos = pos.copy()
        vrot = vrot.copy()
        if flip:
            pos[0]*=-1
            vrot[2]*=-1
            vrot[3]*=-1

        t1 = np.matmul(kp, rot3d_q_matrix(vrot).T) - pos
        pixel = [pixel[0]-dim[0]*0.5, pixel[1]-dim[1]*0.5]
        t2 = t1[:2]/t1[2:3]
        t2[0] *= -fc*(sensor[0]/2.)
        t2[1] *= fc*(sensor[0]/2.)
        return (t2[0]-pixel[0])**2 + (t2[1]-pixel[1])**2

# An array of length 9:
# 0-3 gradient wrt pos
# 3-6 gradient wrt rot
# 6-9 gradient wrt kp
def direct_projection_error_grad(pos, vrot, flip, fc, dim, pixel, kp, sensor):
        pos = pos.copy()
        vrot = vrot.copy()
        if flip:
            pos[0]*=-1
            vrot[1]*=-1
            vrot[2]*=-1

        rt = rot3d_matrix(vrot).T
        t1 = np.matmul(kp, rt) - pos

        #dt1_dkpx = np.matmul([1,0,0],rt)
        #dt1_dkpy = np.matmul([0,1,0],rt)
        #dt1_dkpz = np.matmul([0,0,1],rt)
        dt1_drot = np.matmul(kp, rot3d_matrix_grad(vrot)[1].transpose([0,2,1]))
        dt1_dpos = -np.eye(3,dtype=np.float32)

        #gt1 = np.concatenate([dt1_dpos, dt1_drot, np.stack([dt1_dkpx, dt1_dkpy, dt1_dkpz], axis=1)], axis=1) # 3,9
        gt1 = np.concatenate([dt1_dpos, dt1_drot, rt.T], axis=1) # 3,9
        pixel = [pixel[0]-dim[0]*0.5, pixel[1]-dim[1]*0.5] 

        t2 = t1[:2]/t1[2:3]

        gt2 = gt1[:2,:] / t1[2:3] - gt1[2:3,:] * t1[:2,None] / (t1[2:3] ** 2)

        t2[0] *= -fc*(sensor[0]/2.)
        t2[1] *= fc*(sensor[0]/2.)
        gt2[0,:] *= -fc*(sensor[0]/2.)
        gt2[1,:] *= fc*(sensor[0]/2.)

        g = 2*(t2[0]-pixel[0])*gt2[0,:] + 2*(t2[1]-pixel[1])*gt2[1,:]
        if flip:
            g[0] *= -1
            g[4] *= -1
            g[5] *= -1
        return g
        #return (t2[0]-pixel[0])**2 + (t2[1]-pixel[1])**2

def direct_projection_error_q_grad(pos, vrot, flip, fc, dim, pixel, kp, sensor):
        pos = pos.copy()
        vrot = vrot.copy()
        kp = np.array(kp)
        if flip:
            pos[0]*=-1
            vrot[2]*=-1
            vrot[3]*=-1

        rq = rot3d_q_matrix(vrot).T
        t1 = np.matmul(kp, rq) - pos

        rqg = rot3d_q_matrix_grad(vrot)[1].transpose([2,0,1])

        #dt1_drot = np.einsum('i,ijk->jk', kp, rqg)
        dt1_drot = np.matmul(kp[None,:], rqg.reshape([3,12])).reshape([4,3])
        dt1_dpos = -np.eye(3,dtype=np.float32)
        gt1 = np.concatenate([dt1_dpos, dt1_drot.T, rq.T], axis=1) # 3,9        

        pixel = [pixel[0]-dim[0]*0.5, pixel[1]-dim[1]*0.5] 

        t2 = t1[:2]/t1[2:3]

        gt2 = gt1[:2,:] / t1[2:3] - gt1[2:3,:] * t1[:2,None] / (t1[2:3] ** 2)

        t2[0] *= -fc*(sensor[0]/2.)
        t2[1] *= fc*(sensor[0]/2.)
        gt2[0,:] *= -fc*(sensor[0]/2.)
        gt2[1,:] *= fc*(sensor[0]/2.)

        g = 2*(t2[0]-pixel[0])*gt2[0,:] + 2*(t2[1]-pixel[1])*gt2[1,:]
        if flip:
            g[0] *= -1
            g[5] *= -1
            g[6] *= -1
        return g
        #return (t2[0]-pixel[0])**2 + (t2[1]-pixel[1])**2


def direct_projection_error_test(): #(pos, vrot, flip, fc, dim, pixel, kp):
    pos = [-0.66322065, -1.10006755, 87.80196103] 
    vrot = [-0.21344626, -0.37478793, -0.02222167] 
    flip = True
    fc = 16.666666666666668 
    dim = [4016, 6016] 
    pixel = [2379, 2376] 
    kp = [0., 0., 0.]
    sensor = [6016, 4016]
    flip=True
    pos[1] += 0.25
    pos[2] += 0.1
    pos[0] -= 0.1
    kp[0] -= 0.1
    kp[2] += 0.1
    base = direct_projection_error(pos, vrot, flip, fc, dim, pixel, kp, sensor)
    grad = direct_projection_error_grad(pos, vrot, flip, fc, dim, pixel, kp, sensor)
    print(base)
    fail = False
    for eps in [1e-4]:
        for k in range(9):
            d = np.zeros([3],dtype=np.float32)
            d[k%3]=eps
            if k<3:
              check = direct_projection_error(pos+d, vrot, flip, fc, dim, pixel, kp, sensor)            
            elif k<6:
              check = direct_projection_error(pos, vrot+d, flip, fc, dim, pixel, kp, sensor)
            else:
              check = direct_projection_error(pos, vrot, flip, fc, dim, pixel, kp+d, sensor)

            print(k, grad[k], (check-base)/eps, grad[k] / ( (check-base)/eps))
            if abs(grad[k] / ( (check-base)/eps) - 1.0) > 0.01:
                fail = True

    print("direct_projection_error_test", "FAIL" if fail else "PASS")
    #exit(0)

#direct_projection_error_test()

def direct_projection_error_q_test(): 
    pos = [-0.66322065, -1.10006755, 87.80196103] 
    vrot = [-0.21344626, -0.37478793, -0.02222167] 
    flip = True
    fc = 16.666666666666668 
    dim = [4016, 6016] 
    pixel = [2379, 2376] 
    kp = [0., 0., 0.]
    sensor = [6016, 4016]
    flip=True
    pos[1] += 0.25
    pos[2] += 0.1
    pos[0] -= 0.1
    kp[0] -= 0.1
    kp[2] += 0.1
    base_euler = direct_projection_error(pos, vrot, flip, fc, dim, pixel, kp, sensor) 
    vrot = rot3d_to_quaternion(vrot)
    base = direct_projection_error_q(pos, vrot, flip, fc, dim, pixel, kp, sensor)
    grad = direct_projection_error_q_grad(pos, vrot, flip, fc, dim, pixel, kp, sensor)
    #print(base_euler, base)
    fail = False
    if abs(base_euler-base) > 0.001*base:
        fail = True
    for eps in [1e-4]:
        for k in range(10):
            if k<3:
                d = np.zeros([3],dtype=np.float32)
                d[k]=eps
                check = direct_projection_error_q(pos+d, vrot, flip, fc, dim, pixel, kp, sensor)            
            elif k<7:
                d = np.zeros([4],dtype=np.float32)
                d[k-3]=eps
                check = direct_projection_error_q(pos, vrot+d, flip, fc, dim, pixel, kp, sensor)
            else:
                d = np.zeros([3],dtype=np.float32)
                d[k-7]=eps
                check = direct_projection_error_q(pos, vrot, flip, fc, dim, pixel, kp+d, sensor)

            #print(k, grad[k], (check-base)/eps, grad[k] / ( (check-base)/eps))
            if abs(grad[k] / ( (check-base)/eps) - 1.0) > 0.01:
                fail = True

    print("direct_projection_error_test", "FAIL" if fail else "PASS")
    #exit(0)

#direct_projection_error_q_test()
#exit(0)


# Evaluate projection errors and gradients using three different methods;
# verify that they all agree
#
def projection_error_test():
    vars = np.array([
     [-6.37893361e-01, -1.05559880e+00,  8.43259540e+00, -2.96032362e-01, -3.36844320e-01,  6.44931696e-03],
     [ 1.02212846e+00, -4.17296974e+00,  6.78959051e+00,  1.43177590e+00,  1.06606952e+00,  1.52263840e+00],
     [ 7.82244594e-02, -1.63538445e-01,  7.89156967e+00, -1.49818104e-01,  4.89293833e-02, -5.06855076e-02],
     [-9.43539676e-01, -3.76320746e-01,  9.26695416e+00, -1.95506147e-02, -7.98634613e-01, -4.93341617e-01],
     [ 1.80399366e-01, -4.11990901e-01,  7.86660391e+00,  2.17859847e-01,  5.33561580e-01,  1.45312582e-02],
     [-2.74625400e-01, -3.19725097e-01,  8.47515331e+00, -1.57313610e-02,  2.21406670e-01, -9.32123781e-02],
     [-4.96649257e-01, -2.39496051e+00,  6.66410262e+00, -2.96647525e-01, -3.53494487e-01, -1.10218948e-01],
     [-2.80614489e-01,  4.55933774e-01,  5.43319105e+00, -6.97247447e-02,  7.07228725e-02, -1.71991726e-01],
     [ 4.25324878e+00, -9.86438730e-01,  7.59384462e+00, -1.50370692e+00, -1.25073847e+00,  1.35424473e+00],
     [ 3.29204067e+00, -2.31635514e+00,  9.06903914e+00, -1.10825792e-02, -3.27177223e-01, -2.90164582e-02],
     [ 1.06945931e+00, -6.54533362e+00,  9.29193794e+00, -1.21906637e-01,  4.89046453e-02, -1.45352558e-02],
     [ 1.47746979e+00, -8.40255834e+00,  1.46934583e+01, -3.30540613e+00, -6.58683543e-01,  3.14267156e+00],
     [ 3.72240857e+00, -1.84638116e+00,  9.30539753e+00, -6.32412092e+00, -7.73744501e-02, -7.98768505e-02],])

    vars[0,3] += 1.0 # to induce a nonzero rotation cue penalty
    kps = {
        6: np.array([0., 0., 0.]), 
        7: np.array([-0.20844711,  1.04908271,  0.25915972]), 
        8: np.array([-1.27124569,  1.17686692, -0.23471837]), 
        9: np.array([0.20844711, 1.04908271, 0.25915972]), 
        10: np.array([ 1.27124569,  1.17686692, -0.23471837])}

    for k in kps:
        kps[k][0] += 0.1
        kps[k][1] += 0.1
        kps[k][2] += 0.1

    rotation_estimates = [np.array([[ 0.96750283, -0.10174885,  0.23148531],
       [ 0.12376198,  0.98886695, -0.08261428],
       [-0.22050226,  0.10857863,  0.96932421]]), np.array([[ 0.08809358,  0.60638073, -0.79027965],
       [ 0.05237119,  0.78944737,  0.61158001],
       [ 0.99473453, -0.09526416,  0.03778836]]), None, None, None, None, None, None, None, None, None, None, None]

    v = [(0, False, 6, [2379, 2376]),  (1, False, 6, [1742, 1928]), (2, False, 6, [2953, 1899]),  (3, False, 6, [3513, 1809]), 
         (4, False, 6, [2920, 1827]),  (5, False, 6, [2158, 2818]), (6, False, 6, [2134, 2376]),  (7, False, 6, [3267, 2435]), 
         (8, False, 6, [2237, 1832]),  (9, False, 6, [2431, 1601]), (10, False, 6, [1846, 2010]), (12, False, 6, [2317, 1622]), (0, True, 6, [1637, 2376]), 
         (1, True, 6, [2274, 1928]), (2, True, 6, [3063, 1899]), (3, True, 6, [2503, 1809]), (4, True, 6, [3096, 1827]), (5, True, 6, [1858, 2818]), (6, True, 6, [1882, 2376]), (7, True, 6, [2749, 2435]), (8, True, 6, [3779, 1832]), (9, True, 6, [3585, 1601]), (10, True, 6, [2170, 2010]), (12, True, 6, [3587, 1622]), (0, False, 7, [2283, 1786]), (4, False, 7, [2876, 1419]), (5, False, 7, [2009, 2213]), (3, False, 7, [3265, 1356]), (2, False, 7, [2810, 1250]), (6, False, 7, [2063, 2125]), (7, False, 7, [2938, 1517]), 
         (8, False, 7, [2296, 1649]), (9, False, 7, [2395, 1422]), (10, False, 7, [1811, 1837]), (12, False, 7, [2266, 1442]), (0, True, 7, [1514, 1767]), (4, True, 7, [2992, 1397]), (5, True, 7, [1780, 2188]), (3, True, 7, [2622, 1247]), (2, True, 7, [2961, 1227]), (1, True, 7, [2132, 1688]), (6, True, 7, [1855, 2097]), (7, True, 7, [2712, 1444]), (9, True, 7, [3558, 1420]), (10, True, 7, [2139, 1833]), (12, True, 7, [3568, 1441]), (0, False, 8, [1577, 1752]), (3, False, 8, [2675, 1652]), (2, False, 8, [2186, 1236]), 
         (5, False, 8, [1497, 2297]), (4, False, 8, [2625, 1508]), (6, False, 8, [1762, 2143]), (7, False, 8, [2064, 1656]), (8, False, 8, [2154, 1647]), (9, False, 8, [2196, 1427]), (10, False, 8, [1668, 1833]), (11, False, 8, [1846, 2003]), (12, False, 8, [2097, 1457]), (0, True, 8, [1075, 1635]), (1, True, 8, [1999, 1788]), (2, True, 8, [2298, 1156]), (4, True, 8, [2505, 1417]), (5, True, 8, [1122, 2132]), (3, True, 8, [2515, 1017]), (6, True, 8, [1661, 2017]), (7, True, 8, [1779, 1277]), (9, True, 8, [3420, 1416]), (10, True, 8, [1992, 1828]), (12, True, 8, [3403, 1428]), (0, False, 9, [2502, 1767]), 
         (4, False, 9, [3024, 1397]), (5, False, 9, [2236, 2188]), (3, False, 9, [3394, 1247]), (2, False, 9, [3055, 1227]), (1, False, 9, [1884, 1688]), (6, False, 9, [2161, 2097]), (7, False, 9, [3304, 1444]), (9, False, 9, [2458, 1420]), (10, False, 9, [1877, 1833]), (12, False, 9, [2336, 1441]), (0, True, 9, [1733, 1786]), (4, True, 9, [3140, 1419]), (5, True, 9, [2007, 2213]), (3, True, 9, [2751, 1356]), (2, True, 9, [3206, 1250]), (6, True, 9, [1953, 2125]), (7, True, 9, [3078, 1517]), (8, True, 9, [3720, 1649]), (9, True, 9, [3621, 1422]), (10, True, 9, [2205, 1837]), (12, True, 9, [3638, 1442]), 
         (0, False, 10, [2941, 1635]), (1, False, 10, [2017, 1788]), (2, False, 10, [3718, 1156]), (4, False, 10, [3511, 1417]), (5, False, 10, [2894, 2132]), (3, False, 10, [3501, 1017]), (6, False, 10, [2355, 2017]), (7, False, 10, [4237, 1277]), (9, False, 10, [2596, 1416]), (10, False, 10, [2024, 1828]), (12, False, 10, [2501, 1428]), (0, True, 10, [2439, 1752]), (3, True, 10, [3341, 1652]), (2, True, 10, [3830, 1236]), (5, True, 10, [2519, 2297]), (4, True, 10, [3391, 1508]), (6, True, 10, [2254, 2143]), (7, True, 10, [3952, 1656]), (8, True, 10, [3862, 1647]), (9, True, 10, [3820, 1427]), (10, True, 10, [2348, 1833]), (11, True, 10, [2024, 2003]), (12, True, 10, [3807, 1457])]
    frames = [['Depositphotos_403817598_XL.jpg', 4016, 6016, 16.666666666666668], ['Depositphotos_404425926_XL.jpg', 4016, 6016, 5.833333333333333], 
              ['Depositphotos_404429526_XL.jpg', 6016, 4016, 16.666666666666668], ['Depositphotos_404431844_XL.jpg', 6016, 4016, 16.666666666666668], 
              ['Depositphotos_404427306_XL.jpg', 6016, 4016, 11.11111111111111], ['Depositphotos_404432324_XL.jpg', 4016, 6016, 16.666666666666668], 
              ['Depositphotos_404425532_XL.jpg', 4016, 6016, 5.833333], ['Depositphotos_402133888_XL.jpg', 6016, 4010, 16.666667], 
              ['Depositphotos_429171626_XL.jpg', 6016, 4016, 4.555556], ['Depositphotos_404428334_XL.jpg', 6016, 4016, 5.277778], 
              ['Depositphotos_414209048_XL.jpg', 4016, 6016, 4.722222], ['Depositphotos_401039122_XL.jpg', 3870, 5805, 4.722222], 
              ['Depositphotos_404428352_XL.jpg', 5904, 3877, 5.277778], ['Depositphotos_403817598_XL.jpg', 4016, 6016, 16.666666666666668], 
              ['Depositphotos_404425926_XL.jpg', 4016, 6016, 5.833333333333333], ['Depositphotos_404429526_XL.jpg', 6016, 4016, 16.666666666666668], 
              ['Depositphotos_404431844_XL.jpg', 6016, 4016, 16.666666666666668], ['Depositphotos_404427306_XL.jpg', 6016, 4016, 11.11111111111111], 
              ['Depositphotos_404432324_XL.jpg', 4016, 6016, 16.666666666666668], ['Depositphotos_404425532_XL.jpg', 4016, 6016, 5.833333], 
              ['Depositphotos_402133888_XL.jpg', 6016, 4010, 16.666667], ['Depositphotos_429171626_XL.jpg', 6016, 4016, 4.555556], 
              ['Depositphotos_404428334_XL.jpg', 6016, 4016, 5.277778], ['Depositphotos_414209048_XL.jpg', 4016, 6016, 4.722222], 
              ['Depositphotos_401039122_XL.jpg', 3870, 5805, 4.722222], ['Depositphotos_404428352_XL.jpg', 5904, 3877, 5.277778]]
    z_scale = 10.0
    sensor = [6016,4016]
    Nf = len(frames)//2
    nobs = max(kps.keys()) + 1
    #print(vars[2])
    head=True
    sum1 = 0
    sum2 = 0
    sum3 = 0
    sum_q = 0
    #v = pixel_generator(head, kps) 
    #print(v)
    #print(frames)

    rot_sum = 0
    rot_sum_q = 0

    grad_method1 = np.zeros([Nf*6+nobs*3],dtype=float)
    grad_method2 = np.zeros([Nf*6+nobs*3],dtype=float)
    grad_numeric = np.zeros([Nf*6+nobs*3],dtype=float)

    grad_method_q = np.zeros([Nf*7+nobs*3],dtype=float)
    grad_numeric_q = np.zeros([Nf*7+nobs*3],dtype=float)

    rot_qs = [rot3d_to_quaternion(vars[j,3:6]) for j in range(Nf)]
    rot_qs = np.array(rot_qs)

    for j in range(Nf):
        rot_sum += rotation_cue_penalty(rotation_estimates[j], vars[j,3:6])
        grad_method2[j*6+3:j*6+6] += rotation_cue_penalty_grad(rotation_estimates[j], vars[j,3:6])

        rot_sum_q += rotation_q_cue_penalty(rotation_estimates[j], rot_qs[j])
        grad_method_q[j*7+3:j*7+7] += rotation_q_cue_penalty_grad(rotation_estimates[j], rot_qs[j])

    for row in v:
        j, flip, obs_num, pixel = row 
        pos_j = vars[j,0:3].copy()
        vrot_j = vars[j,3:6].copy()
        pos_j[2] *= z_scale

        #print(vars.shape)
        #pos_j[2] *= z_scale
        pos_j = np.array(rotate3_inv(pos_j, vrot_j))
        if flip:
            pos_j[0]*=-1
            vrot_j[1]*=-1
            vrot_j[2]*=-1
        bs = best_point_solver(sensor, [[pos_j, vrot_j, frames[j%Nf][3], frames[j%Nf][1:3]]], [pixel])
        s = bs.eval(kps[obs_num])
        sum1 += s
        grad_method1[Nf*6+obs_num*3:Nf*6+obs_num*3+3] += bs.eval_grad(kps[obs_num])

    rot_cue_coverage = []

    for row in v:
        j, flip, obs_num, pixel = row 
        pos_j = vars[j,0:3].copy()
        vrot_j = vars[j,3:6].copy()
        pos_j[2] *= z_scale

        if flip:
            pos_j[0]*=-1
            vrot_j[1]*=-1
            vrot_j[2]*=-1

        f = frames[j]
        vv = np.array([[kps[obs_num][0], kps[obs_num][1], kps[obs_num][2], pixel[0]-f[1]*0.5, pixel[1]-f[2]*0.5]])
        #v = np.concatenate([points3d, pixels - np.array(f[1:3])[None,:]/2.], axis=1)
        #print(len(results))
        scale0 = 0.5*sensor[0]
        camera_array = np.concatenate([pos_j,vrot_j], axis=0)
        sp = single_frame_optimizer()
        sp.front_only = False
        sp.pixels = vv
        sp.weights = np.array([1],dtype=np.float32)
        fc = f[3]
        sp.dim = f[1:3]
        sp.pixel_scale = np.array([-fc*(sensor[0]/2.), fc*(sensor[0]/2.)])
        if j in rot_cue_coverage:
            sp.rot_est = None
        else:
            sp.rot_est = None if flip else rotation_estimates[j]
            rot_cue_coverage.append(j)
        sp.rot_est_tol = 0.8
        sp.rot_est_lambda = 1e6
        s, sg = sp.eval_and_grad(camera_array)
        sg[2] *= z_scale
        if flip:
            sg[0] *= -1
            sg[4] *= -1
            sg[5] *= -1
        grad_method1[j*6:j*6+6] += sg
        sum2 += s

    #sum3 = 0
    state = np.zeros([Nf*6 + nobs*3], dtype=np.float32)
    state[:Nf*6] = vars.reshape([-1])
    for k in range(nobs):
        if k in kps:
            state[Nf*6+k*3:Nf*6+k*3+3] = kps[k]

    #v = pixel_generator(head, kps) 
    for row in v:
        j, flip, obs_num, pixel = row 
        pos_j = state[j*6:j*6+3].copy()
        vrot_j = state[j*6+3:j*6+6].copy()
        pos_j[2] *= z_scale
        kp = state[Nf*6+obs_num*3:Nf*6+obs_num*3+3]
        s = direct_projection_error(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
        sg = direct_projection_error_grad(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
        #direct_projection_error_test(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
        sg[2] *= z_scale
        grad_method2[j*6:j*6+6] += sg[:6]
        grad_method2[Nf*6+obs_num*3:Nf*6+obs_num*3+3] += sg[6:]
        sum3 += s

    eps = 1e-4
    for k in range(grad_numeric.shape[0]):
        sum_delta = 0
        for j in range(Nf):
            delta = np.zeros([3],dtype=float)
            if k>=j*6+3 and k<j*6+6:
                delta[k-(j*6+3)] = eps
            sum_delta += rotation_cue_penalty(rotation_estimates[j], vars[j,3:6] + delta)

        for row in v:
            st = state.copy()
            st[k] += eps
            j, flip, obs_num, pixel = row 
            pos_j = st[j*6:j*6+3].copy()
            vrot_j = st[j*6+3:j*6+6].copy()
            kp = st[Nf*6+obs_num*3:Nf*6+obs_num*3+3].copy()
            pos_j[2] *= z_scale
            s = direct_projection_error(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
            sum_delta += s
        grad_numeric[k] = (sum_delta-(sum3+rot_sum)) / eps


    state = np.zeros([Nf*7 + nobs*3], dtype=np.float32)
    state[:Nf*7] = np.concatenate([vars[:,:3], rot_qs], axis=1).reshape([-1])
    for k in range(nobs):
        if k in kps:
            state[Nf*7+k*3:Nf*7+k*3+3] = kps[k]

    #v = pixel_generator(head, kps) 
    for row in v:
        j, flip, obs_num, pixel = row 
        pos_j = state[j*7:j*7+3].copy()
        vrot_j = state[j*7+3:j*7+7].copy()
        pos_j[2] *= z_scale
        kp = state[Nf*7+obs_num*3:Nf*7+obs_num*3+3]
        s = direct_projection_error_q(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
        sum_q += s

        sg = direct_projection_error_q_grad(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
        sg[2] *= z_scale
        grad_method_q[j*7:j*7+7] += sg[:7]
        grad_method_q[Nf*7+obs_num*3:Nf*7+obs_num*3+3] += sg[7:]

    for k in range(grad_numeric_q.shape[0]):
        sum_delta = 0
        for j in range(Nf):
            delta = np.zeros([4],dtype=float)
            if k>=j*7+3 and k<j*7+7:
                delta[k-(j*7+3)] = eps
            sum_delta += rotation_q_cue_penalty(rotation_estimates[j], rot_qs[j] + delta)

        for row in v:
            st = state.copy()
            st[k] += eps
            j, flip, obs_num, pixel = row 
            pos_j = st[j*7:j*7+3].copy()
            vrot_j = st[j*7+3:j*7+7].copy()
            kp = st[Nf*7+obs_num*3:Nf*7+obs_num*3+3].copy()
            pos_j[2] *= z_scale
            s = direct_projection_error_q(pos_j, vrot_j, flip, frames[j%Nf][3], frames[j%Nf][1:3], pixel, kp, sensor)
            sum_delta += s
        grad_numeric_q[k] = (sum_delta-(sum_q+rot_sum_q)) / eps

    print(rot_sum, rot_sum_q)
    print(sum1+rot_sum, sum2, sum3+rot_sum, sum_q+rot_sum_q)
    fail = False
    if abs(sum1+rot_sum-sum2) > 100:
        fail = True
    if abs(sum3+rot_sum-sum2) > 100:
        fail = True
    gradient_error_counts = [0,0,0]
    for k in range(grad_numeric.shape[0]):
        v1 = grad_numeric[k]
        v2 = grad_method1[k]
        v3 = grad_method2[k]
        if abs(v1)<1:
            continue
        if abs(v2-v1)>0.1*abs(v1):
            gradient_error_counts[0] += 1
        if abs(v3-v1)>0.1*abs(v1):
            gradient_error_counts[1] += 1
        #print(k, grad_method1[k], grad_method2[k], grad_numeric[k], "+++" if abs(v2-v1)>0.1*abs(v1) else "", "***" if abs(v3-v1)>0.1*abs(v1) else "" )

    for k in range(grad_numeric_q.shape[0]):
        v1 = grad_numeric_q[k]
        v2 = grad_method_q[k]
        if abs(v1)<1:
            continue
        if abs(v2-v1)>0.1*abs(v1):
            gradient_error_counts[2] += 1

    #print("Gradient errors:", gradient_error_counts)
    if gradient_error_counts[0]>0 or gradient_error_counts[1]>0 or gradient_error_counts[2]>0:
        fail = True

#        print(k, grad_method_q[k], grad_numeric_q[k])
    print("projection_error_test", "FAIL" if fail else "PASS")
    #exit(0)

#projection_error_test()
#exit(0)