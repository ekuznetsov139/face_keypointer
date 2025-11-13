import math
import autograd
from autograd import numpy as np

def rotate_x(pos, phi):
    cp = np.cos(phi)
    sp = np.sin(phi)
    return [pos[0], pos[1]*cp - pos[2]*sp,  pos[1]*sp + pos[2]*cp]

def rotate_z(pos, phi):
    cp = np.cos(phi)
    sp = np.sin(phi)
    return [pos[0]*cp + pos[1]*sp, -pos[0]*sp + pos[1]*cp, pos[2]]

def rotate_y(pos, phi):
    cp = np.cos(phi)
    sp = np.sin(phi)
    return [pos[0]*cp + pos[2]*sp, pos[1], -pos[0]*sp + pos[2]*cp]

def rot3d_matrix_ref(rot):
    mat = np.zeros([3,3],dtype=np.float32)
    mat[:,0] = rotate_x(rotate_y(rotate_z([1,0,0], rot[2]),-rot[1]),-rot[0])
    mat[:,1] = rotate_x(rotate_y(rotate_z([0,1,0], rot[2]),-rot[1]),-rot[0])
    mat[:,2] = rotate_x(rotate_y(rotate_z([0,0,1], rot[2]),-rot[1]),-rot[0])
    return mat

def rot3d_matrix(rot):
    cp0 = np.cos(rot[0])
    cp1 = np.cos(rot[1])
    cp2 = np.cos(rot[2])
    sp0 = -np.sin(rot[0])
    sp1 = -np.sin(rot[1])
    sp2 = np.sin(rot[2])
    mat =  np.array([
            [cp1*cp2,                cp1*sp2,    sp1],
            [-cp0*sp2  + sp0*sp1*cp2,   cp0*cp2 + sp0*sp1*sp2, -sp0*cp1],
            [-(sp0*sp2+cp0*sp1*cp2),   sp0*cp2 -cp0*sp1*sp2,  cp0*cp1]
            ], dtype=float)
    return mat

def v_rot3d_matrix(rot):
    cp0 = np.cos(rot[:,0])
    cp1 = np.cos(rot[:,1])
    cp2 = np.cos(rot[:,2])
    sp0 = -np.sin(rot[:,0])
    sp1 = -np.sin(rot[:,1])
    sp2 = np.sin(rot[:,2])
    mat = np.zeros([len(rot),3,3],dtype=float)
    mat[:,0,0] = cp1*cp2
    mat[:,0,1] = cp1*sp2
    mat[:,0,2] = sp1
    mat[:,1,0] = -cp0*sp2  + sp0*sp1*cp2
    mat[:,1,1] = cp0*cp2 + sp0*sp1*sp2
    mat[:,1,2] = -sp0*cp1
    mat[:,2,0] = -(sp0*sp2+cp0*sp1*cp2)
    mat[:,2,1] = sp0*cp2 -cp0*sp1*sp2
    mat[:,2,2] = cp0*cp1
    return mat

def mat_to_rot3d(rot):
    v = [0,0,0] #np.zeros([3],dtype=float)
    v[1] = -math.asin(rot[0,2])
    if abs(math.cos(v[1]))>1e-6:
        v[0] = math.atan2(rot[1,2], rot[2,2])
        v[2] = math.atan2(rot[0,1], rot[0,0])
    else:
        v[0] = 0
        v[2] = math.atan2(-rot[1,0], rot[1,1])
    # if cos(v1) is zero, the matrix is
    # 0                     0                  1
    # -cp0*sp2+/-sp0*cp2    cp0*cp2+/-sp0*sp2  0
    # -sp0*sp2-/+cp0*cp2    sp0*cp2-/+cp0*sp2  0
    #
    # or
    # 0    0    1
    # -sin(p2-/+p0)     cos(p2-/+p0)    
    # -cos(p2-/+p0)     -sin(p2-/+p0)    
    return v

def mat_to_rot3d_grad(rot):
    v = np.zeros([3,3,3],dtype=float)
    v1 = -math.asin(rot[0,2])
    if abs(1.-rot[0,2]**2)<1e-7:
        v[0,2,1] = 0.0
    else:
        v[0,2,1] = -1./math.sqrt(1.-rot[0,2]**2)
    if abs(math.cos(v1))>1e-6:
        #phi = math.atan2(x, y)
        #phi_grad = (x'*y - x*y') / (x**2+y**2)
        v[1,2,0] = rot[2,2]/(rot[1,2]**2+rot[2,2]**2)
        v[2,2,0] = -rot[1,2]/(rot[1,2]**2+rot[2,2]**2)
        v[0,1,2] = rot[0,0]/(rot[0,1]**2+rot[0,0]**2)
        v[0,0,2] = -rot[0,1]/(rot[0,1]**2+rot[0,0]**2)
        #v[0] = math.atan2(rot[1,2], rot[2,2])
        #v[2] = math.atan2(rot[0,1], rot[0,0])
    else:
        #print("Degenerate")
        #v[0] = 0
        #v[2] = math.atan2(-rot[1,0], rot[1,1])
        v[1,0,2] = -rot[1,1]/(rot[1,0]**2+rot[1,1]**2)
        v[1,1,2] = -rot[1,0]/(rot[1,0]**2+rot[1,1]**2)
    return v


def mat_to_rot3d_grad_test():
    for r in [[0.1,0.2,0.3], [0.3, 0.2, 0.1], [0.5, math.pi/2., 0.3]]:
        m = rot3d_matrix(r)
        g = mat_to_rot3d_grad(m)
        print("analytic", g)
        #m2 = rot3d_matrix(r)
        r2 = mat_to_rot3d(m)
        #print(r, r2)
        eps = 0.000001
        for k in range(3):
            for n in range(3):
                m2 = m.copy()
                m2[k,n] += eps
                r2d = mat_to_rot3d(m2)
                g_num = (r2d - r2)/eps
                print(g_num)
                print(k, g_num-g[k,n,:])
                #print(r1, r2)
                #print(r1-r2)

#mat_to_rot3d_grad_test()
#exit(0)

def rot_matrix_check():
    rot=np.array([0.1,0.2,1.3],dtype=float)
    r1 = rot3d_matrix(rot)
    #r2 = rot3d_matrix_2(rot)
    check = mat_to_rot3d(r1)
    print(rot, check)
    rot=np.array([0.0,math.pi/2.,0.3],dtype=float)
    r1 = rot3d_matrix(rot)
    check = mat_to_rot3d(r1)
    print(rot, check)

#rot_matrix_check()
#exit(0)

def rot3d_matrix_grad(rot):
    cp0 = math.cos(rot[0])
    cp1 = math.cos(rot[1])
    cp2 = math.cos(rot[2])
    sp0 = -math.sin(rot[0])
    sp1 = -math.sin(rot[1])
    sp2 = math.sin(rot[2])
    mat =  np.array([
            [cp1*cp2,                cp1*sp2,    sp1],
            [-cp0*sp2  + sp0*sp1*cp2,   cp0*cp2 + sp0*sp1*sp2, -sp0*cp1],
            [-(sp0*sp2+cp0*sp1*cp2),   sp0*cp2 -cp0*sp1*sp2,  cp0*cp1]
            ], dtype=float)

    mat_grad0 = [[0,                0,    0],
            [-sp0*sp2 - cp0*sp1*cp2,   sp0*cp2 - cp0*sp1*sp2, cp0*cp1],
            [(cp0*sp2-sp0*sp1*cp2),  -cp0*cp2-sp0*sp1*sp2,  sp0*cp1]]

    mat_grad1 =  [[sp1*cp2,    sp1*sp2,    -cp1],
            [-sp0*cp1*cp2,    -sp0*cp1*sp2,  -sp1*sp0],
            [cp0*cp1*cp2, cp0*cp1*sp2,  cp0*sp1]]

    mat_grad2 =  [[-cp1*sp2,         cp1*cp2,    0],
            [ -cp0*cp2 - sp0*sp1*sp2,   -cp0*sp2 + sp0*sp1*cp2, 0],
            [-sp0*cp2+cp0*sp1*sp2, -sp0*sp2-cp0*sp1*cp2,  0]]

    return mat, np.array([mat_grad0, mat_grad1, mat_grad2],dtype=float).transpose([1,0,2])


def grad_matrix_check():
    rot=[0.1,0.2,0.3]
    r1 = np.array(rot3d_matrix(rot))
    r2,r2g = rot3d_matrix_grad(rot)
    r2 = np.array(r2)
    print(r1)
    print(r2)
    print(r1-r2)

    print(r2g[0])
    print(1000.*(np.array(rot3d_matrix([0.101,0.2,0.3]))-r1))

    print(r2g[1])
    print(1000.*(np.array(rot3d_matrix([0.1,0.201,0.3]))-r1))

    print(r2g[2])
    print(1000.*(np.array(rot3d_matrix([0.1,0.2,0.301]))-r1))

#grad_matrix_check()
#exit(0)


def rot3d_matrix_inv_2d(rot):
    mat = np.zeros([3,3],dtype=float)
    #mat[:,0] = rotate_z(rotate_y(rotate_x([1,0,0], rot[0]),rot[1]),-rot[2])
    #mat[:,1] = rotate_z(rotate_y(rotate_x([0,1,0], rot[0]),rot[1]),-rot[2])
    #mat[:,2] = rotate_z(rotate_y(rotate_x([0,0,1], rot[0]),rot[1]),-rot[2])
    #print("Correct:", mat)
    cp1 = math.cos(rot[1])
    cp2 = math.cos(rot[2])
    sp1 = math.sin(rot[1])
    sp2 = math.sin(rot[2])
    mat = [[cp1*cp2, -sp2, sp1*cp2],
            [cp1*sp2, cp2, sp1*sp2],
            [-sp1, 0, cp1]]
    return np.array(mat)


def rot3d_matrix_inv(rot):
    mat = np.zeros([3,3],dtype=float)
    #mat[:,0] = rotate_z(rotate_y(rotate_x([1,0,0], rot[0]),rot[1]),-rot[2])
    #mat[:,1] = rotate_z(rotate_y(rotate_x([0,1,0], rot[0]),rot[1]),-rot[2])
    #mat[:,2] = rotate_z(rotate_y(rotate_x([0,0,1], rot[0]),rot[1]),-rot[2])
    #print("Correct:", mat)
    cp0 = math.cos(rot[0])
    cp1 = math.cos(rot[1])
    cp2 = math.cos(rot[2])
    sp0 = -math.sin(rot[0])
    sp1 = -math.sin(rot[1])
    sp2 = math.sin(rot[2])
    mat = [[cp1*cp2, -cp0*sp2+sp0*sp1*cp2, -sp0*sp2-cp0*sp1*cp2],
            [cp1*sp2, cp0*cp2+sp0*sp1*sp2, sp0*cp2-cp0*sp1*sp2],
            [sp1, -sp0*cp1, cp0*cp1]]
    return np.array(mat)

def rot3d_matrix_inv_grad(rot):
    mat = np.zeros([3,3],dtype=float)
    #mat[:,0] = rotate_z(rotate_y(rotate_x([1,0,0], rot[0]),rot[1]),-rot[2])
    #mat[:,1] = rotate_z(rotate_y(rotate_x([0,1,0], rot[0]),rot[1]),-rot[2])
    #mat[:,2] = rotate_z(rotate_y(rotate_x([0,0,1], rot[0]),rot[1]),-rot[2])
    #print(mat)
    cp0 = math.cos(rot[0])
    cp1 = math.cos(rot[1])
    cp2 = math.cos(rot[2])
    sp0 = -math.sin(rot[0])
    sp1 = -math.sin(rot[1])
    sp2 = math.sin(rot[2])

    mat = np.array([[cp1*cp2, -cp0*sp2+sp0*sp1*cp2, -sp0*sp2-cp0*sp1*cp2],
            [cp1*sp2, cp0*cp2+sp0*sp1*sp2, sp0*cp2-cp0*sp1*sp2],
            [sp1, -sp0*cp1, cp0*cp1]])
    #print(mat)
    rv = np.zeros([3,3,3],dtype=float)
    rv[0] = [[0, -sp0*sp2-cp0*sp1*cp2, cp0*sp2 - sp0*sp1*cp2],
             [0, sp0*cp2-cp0*sp1*sp2, -cp0*cp2 - sp0*sp1*sp2],
             [0, cp0*cp1, sp0*cp1]]
    rv[1] = [[sp1*cp2, -sp0*cp1*cp2, cp0*cp1*cp2],
            [sp1*sp2, -sp0*cp1*sp2, cp0*cp1*sp2],
            [-cp1, -sp0*sp1, cp0*sp1]]
    rv[2] = [[-cp1*sp2, -cp0*cp2-sp0*sp1*sp2, -sp0*cp2+cp0*sp1*sp2],
            [cp1*cp2, -cp0*sp2+sp0*sp1*cp2, -sp0*sp2-cp0*sp1*cp2],
            [0, 0, 0]]
    return mat, rv
    #rv3 = np.zeros([3,3,3],dtype=float)
    #rv3[0,0,0] = 0
    #rv3[0,0,1] = 
    #return mat, rv
    print(rv)
    rv2 = np.zeros([3,3,3],dtype=float)
    for k in range(3):
        dr = np.array(rot)
        dr[k] += 0.00001
        mat1 = np.zeros([3,3],dtype=float)
        mat1[:,0] = rotate_z(rotate_y(rotate_x([1,0,0], dr[0]),dr[1]),-dr[2])
        mat1[:,1] = rotate_z(rotate_y(rotate_x([0,1,0], dr[0]),dr[1]),-dr[2])
        mat1[:,2] = rotate_z(rotate_y(rotate_x([0,0,1], dr[0]),dr[1]),-dr[2])
        rv2[k] = (mat1-mat)*100000.
    print(rv2)
    print(rv-rv2)
    exit(0)
    return mat, np.array(rv).transpose([1,0,2])


def rot2d_matrix(phi):
    return np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])

def rotate_y_matrix(phi):
    return np.array([[math.cos(phi), 0, -math.sin(phi)], [0, 1, 0], [math.sin(phi), 0, math.cos(phi)]])

def rot2d_matrix_grad(phi):
    return np.array([[-math.sin(phi), -math.cos(phi)], [math.cos(phi), -math.sin(phi)]])

def rotate3(pos, rot):
    return rotate_x(rotate_y(rotate_z(pos, rot[2]),-rot[1]),-rot[0])

def rotate3_inv(pos, rot):
    return rotate_z(rotate_y(rotate_x(pos, rot[0]),rot[1]),-rot[2])


def mat_to_quaternion(mat):
    q = np.zeros([4], dtype=float)
    tr = mat[0,0]+mat[1,1]+mat[2,2]
    if tr>0:
        s = math.sqrt(tr+1.0)*2
        q[0] = 0.25*s
        q[1] = (mat[2,1]-mat[1,2])/s
        q[2] = (mat[0,2]-mat[2,0])/s
        q[3] = (mat[1,0]-mat[0,1])/s
    elif mat[0,0]>mat[1,1] and mat[0,0]>mat[2,2]:
        s = math.sqrt(1.0+mat[0,0]-mat[1,1]-mat[2,2])*2
        q[0] = (mat[2,1]-mat[1,2])/s
        q[1] = 0.25*s
        q[2] = (mat[0,1]+mat[1,0])/s
        q[3] = (mat[0,2]+mat[2,0])/s
    elif mat[1,1]>mat[2,2]:
        s = math.sqrt(1.0+mat[1,1]-mat[0,0]-mat[2,2])*2
        q[0] = (mat[0,2]-mat[2,0])/s
        q[1] = (mat[0,1]+mat[1,0])/s
        q[2] = 0.25*s
        q[3] = (mat[1,2]+mat[2,1])/s
    else:
        s = math.sqrt(1.0+mat[2,2]-mat[0,0]-mat[1,1])*2
        q[0] = (mat[1,0]-mat[0,1])/s
        q[1] = (mat[0,2]+mat[2,0])/s
        q[2] = (mat[1,2]+mat[2,1])/s
        q[3] = 0.25*s
    q /= np.linalg.norm(q)
    return q

def rot3d_to_quaternion(r):
    return mat_to_quaternion(rot3d_matrix(r))

def rot3d_q(v, rot):
    r,i,j,k=rot
    s = 1./(i*i+j*j+k*k+r*r)
    result = np.zeros([3],dtype=np.float32)
    result[0] = -(j*j+k*k)*v[0] + (i*j-k*r)*v[1] + (i*k+j*r)*v[2]
    result[1] =  (i*j+k*r)*v[0] - (i*i+k*k)*v[1] + (j*k-i*r)*v[2]
    result[2] =  (i*k-j*r)*v[0] + (j*k+i*r)*v[1] - (i*i+j*j)*v[2]
    return v+result*(s*2.0)

def rot3d_q_matrix(rot):
    #retval = np.zeros([3,3], dtype=float)
    r,i,j,k=rot
    s = 1./(i*i+j*j+k*k+r*r)
    retval = [[ -(j*j+k*k), (i*j-k*r), (i*k+j*r)],
              [ (i*j+k*r), -(i*i+k*k), (j*k-i*r)],
              [ (i*k-j*r), (j*k+i*r), -(i*i+j*j)]]
    return np.array(retval)*(s*2.0) + np.eye(3)


def rot3d_q_matrix_grad(rot):
    #retval = np.zeros([3,3], dtype=float)
    r,i,j,k=rot
    s = 1./(i*i+j*j+k*k+r*r)
    retval = np.array([[ -j*j-k*k, i*j-k*r,  i*k+j*r],
              [ i*j+k*r, -i*i-k*k,  j*k-i*r],
              [ i*k-j*r,  j*k+i*r, -i*i-j*j]])

    # [(j^2+k^2)/(i^2+j^2+k^2+r^2)]'_j = 2j*s - (j^2+k^2) d(1/s)/dj s^2 = 2j*s - (j^2+k^2) 2j * s^2 
    # s [2j + j(j^2+k^2) /(i^2+j^2+k^2+r^2)

    # 1st term: self^2 -> 2 self, self*x -> x, x -> 0
    # 2nd term: d[whatever]/dx = whatever*2x*s^2
    # [j^2 s]'_j = 2js + j^2 ds/dj = 2js + j^2 * 2j * s^2 = 2js + 2j^2 j s^2
    # [jk s]'_j = ks + j ds/dj = ks + 2j^2 s^2 = ks + 2j js^2
    # [ir s]'_j = ir ds/dj = 2ir j s^2

    grad = np.zeros([4,3,3], dtype=float)
    matrix = retval*(s*2.0) + np.eye(3)
    grad_part1 = [
            [  [ 0, -k,  j],
               [ k, 0,  -i],
               [ -j, i, 0] ],
               # i
            [  [ 0, j,  k],
               [j, -2*i, -r],
               [k, r, -2*i]],
            [  [-2*j, i, r],
               [i, 0, k],
               [-r, k, -2*j] ],
            [  [-2*k, -r, i],
                [r, -2*k, j],
                [i, j, 0]]
            ]
    #grad_part2 = np.array(rot)
    return matrix, np.array(grad_part1)*(s*2.0) - retval[None,:,:] * 4.0 * rot[:,None,None]*s*s #*np.eye(3)[None,:,:]


def rotate_2d(v, theta):
    return np.stack([v[:,0]*math.cos(theta)-v[:,1]*math.sin(theta), v[:,0]*math.sin(theta)+v[:,1]*math.cos(theta)], axis=1)


def rot3d_q_matrix_test():
    rot = np.array([0.1, 0.2, 0.3, 0.4])
    rm = rot3d_q_matrix(rot)
    rg = rot3d_q_matrix_grad(rot)[1]
    eps = 1e-6
    error = 0.0
    for i in range(4):
        r2 = rot.copy()
        r2[i] += eps
        rm2 = rot3d_q_matrix(r2)
        rg_i_num = (rm2-rm)/eps
        #print(rg_i_num)
        #print(rg[i] - rg_i_num)
        #print("\n")
        error = max(error, np.max(np.abs(rg[i] - rg_i_num)))
    if error > 1e-4:
        print("rot3d_q_matrix_test FAIL")
        exit(0)
    #print(error)

rot3d_q_matrix_test()
#exit(0)
