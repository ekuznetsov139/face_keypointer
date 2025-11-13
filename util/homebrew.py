import math
import torch
from torch import nn
import numpy as np
import time
import cv2 as cv

class ConvAttnLayer(nn.Module):
    in_channels: int 
    out_channels: int
    do_attn: bool
    do_attn_v2: bool
    def __init__(self, in_channels, out_channels, do_attn, do_attn_v2=False, padding='valid'):
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.do_attn = do_attn and (out_channels >= 8)
        self.do_attn_v2 = do_attn_v2
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels + (4 if self.do_attn else 0), kernel_size=3, padding=padding)
        #self.weighter = nn.Conv2d(in_channels, 1, kernel_size=3, padding='valid').to("cuda")
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        if do_attn_v2:
            attn_dim = out_channels // 2
            self.dense_q = nn.Linear(out_channels, attn_dim)
            self.dense_k = nn.Linear(out_channels, attn_dim)
            self.dense_v = nn.Linear(out_channels, out_channels)

    def forward(self, x):
        y = self.conv(x)
        y = torch.nn.functional.gelu(y)
        if self.do_attn_v2:
            w = y.reshape([y.shape[0], y.shape[1], -1]) # [B, C, HW]
            w = w.permute([0,2,1]) # [B, HW, C]
            w2 = w.reshape([w.shape[0]*w.shape[1], w.shape[2]]) # [BHW, C]
            query = self.dense_q(w2).reshape([w.shape[0], w.shape[1], -1]) # [B,HW,D]
            key = self.dense_k(w2).reshape([w.shape[0], w.shape[1], -1]) # [B,HW,D]
            value = self.dense_v(w2).reshape([w.shape[0], w.shape[1], -1]) # [B,HW,C]

            dim = query.shape[2]
            query = query / (dim ** 0.25)
            key = key / (dim ** 0.25)

            #print(query.shape, key.permute([0,2,1]).shape)
            attn = torch.matmul(query, key.permute([0,2,1])) # [B, HW, HW]
            attn = torch.softmax(attn, dim=2)
            attn_response = torch.matmul(attn, value)
            attn_response = attn_response.permute([0,2,1]).reshape(y.shape)
            return self.pool(y + attn_response)

        elif self.do_attn:
            message = y[:, -8:-4, :, :]
            weight = y[:, -4:, :, :]
            wsh = w.shape 
            message = message.reshape([wsh[0], 4, -1])
            weight = weight.reshape([wsh[0], 4, -1])
            weight = torch.softmax(weight, dim=2)
            weight = weight.reshape(wsh)
            message = torch.sum(message * weight, axis=2)
            #print(y.shape, w.shape)
            direct_output = self.pool(y[:, :-8, :, :])
            message = message[:,:,None,None].repeat(1,1,direct_output.shape[-2],direct_output.shape[-1])
            return torch.concatenate([direct_output, message], axis=1)
        else:
            return self.pool(y)


def log_scale_hsv(x):
    sh = [x.shape[0], 1, x.shape[2], x.shape[3]]
    v = torch.mean(x, axis=1).reshape(sh)
    s = torch.maximum(torch.max(x, axis=1).values - torch.min(x, axis=1).values, torch.tensor(1./256.)).reshape(sh)
    h = x - v
    h_angle = torch.where((h[:,0,:,:]==0.0) & (h[:,1,:,:]==0.0), 0.0, torch.atan2(h[:,0,:,:], h[:,1,:,:])).reshape(sh)

    h = h / s

    #h12 = jnp.concatenate([jnp.sin(h_angle), jnp.cos(h_angle)], axis=3)
    #h2 = jnp.concatenate([jnp.sin(h_angle*2), jnp.cos(h_angle*2)], axis=3)
    #h3 = jnp.concatenate([jnp.sin(h_angle*3), jnp.cos(h_angle*3)], axis=3)

    hs = torch.sin(h_angle)
    hc = torch.cos(h_angle)
    h2s = torch.sin(h_angle*2)
    h2c = torch.cos(h_angle*2)
    h4s = torch.sin(h_angle*4)
    h4c = torch.cos(h_angle*4)

    a = x[:, 3:4, :, :]
    x = torch.log(torch.maximum(x[:, :3, :, :], torch.tensor(1./256.)))
    v = torch.log(torch.maximum(v, torch.tensor(1./256.)))
    s = torch.log(s)
    return torch.concatenate([x, a, v, s, hs, hc, h2s, h2c, h4s, h4c], axis=1)

def log_scale_hsv_2(x):
    assert x.shape[1]==4
    a = x[:, 3:4, :, :]
    x = x[:, :3, :, :]
    sh = [x.shape[0], 1, x.shape[2], x.shape[3]]
    v = torch.mean(x, axis=1).reshape(sh)
    s = torch.maximum(torch.max(x, axis=1).values - torch.min(x, axis=1).values, torch.tensor(1./256.)).reshape(sh)
    h = x - v
    h_angle = torch.where((h[:,0,:,:]==0.0) & (h[:,1,:,:]==0.0), 0.0, torch.atan2(h[:,0,:,:], h[:,1,:,:])).reshape(sh)

    h = h / s

    #h12 = jnp.concatenate([jnp.sin(h_angle), jnp.cos(h_angle)], axis=3)
    #h2 = jnp.concatenate([jnp.sin(h_angle*2), jnp.cos(h_angle*2)], axis=3)
    #h3 = jnp.concatenate([jnp.sin(h_angle*3), jnp.cos(h_angle*3)], axis=3)

    hs = torch.sin(h_angle)
    hc = torch.cos(h_angle)
    h2s = torch.sin(h_angle*2)
    h2c = torch.cos(h_angle*2)
    h4s = torch.sin(h_angle*4)
    h4c = torch.cos(h_angle*4)

    x = torch.log(torch.maximum(x[:, :3, :, :], torch.tensor(1./256.)))
    v = torch.log(torch.maximum(v, torch.tensor(1./256.)))
    s = torch.log(s)
    return torch.concatenate([x, a, v, s, hs, hc, h2s, h2c, h4s, h4c], axis=1)


"""
This model is intended to rate 'visual quality' of input images (256x256, 3 channels + alpha). The output is a single float from 1 to 7 (observed mean for all training images is 4.0).
"""
class QualityModel(nn.Module):
    def __init__(self, D, conv_count, dense_count, do_attn, do_attn_2, log_hsv_fix = False):
        super().__init__()
        convs = []
        in_channels = 12
        out_channels = D
        self.do_attn_2 = do_attn_2
        for j in range(conv_count):
            convs.append(ConvAttnLayer(in_channels=in_channels, out_channels=out_channels, do_attn = do_attn)) # 256 -> 254 -> 127
            in_channels = out_channels
            out_channels = min(out_channels*2, D*4)
        self.convs = nn.ModuleList(convs)
        self.log_hsv_fix = log_hsv_fix

        dense = []
        in_channels = D*4
        out_channels = D
        for j in range(dense_count):
            if j==dense_count-1:
                out_channels = 2
            dense.append(nn.Linear(in_channels, out_channels))
            in_channels = out_channels
        self.dense = nn.ModuleList(dense)
        #print(self.convs, self.dense)
        #self.dense2 = nn.Linear(D, 2)
        #self.dense3 = nn.Linear(1, 1)

    def forward(self, x):
        #print(self.convs)
        kps_layer = x[:, -1:, :, :]
        alpha_layer = x[:, -2:-1, :, :]
        if self.log_hsv_fix:
            x = log_scale_hsv_2(x[:, :-1, :, :])
        else:
            x = log_scale_hsv(x[:, :-1, :, :])
        for j in range(len(self.convs)):
            #print(j, x.shape)
            x = self.convs[j](x)

        # 256 -> 254 -> 127
        # 127 -> 125 -> 63
        # 63 -> 61 -> 30
        # 30 -> 28 -> 14
        # 14 -> 12 -> 6
        # x is now much smaller (it went from 256x256 to either 14x14 or 6x6) and has D*4 channels

        W = x.shape[-1]
        batch = x.shape[0]

        # In pytorch, convolutions are channels-first, but dense layers are channels-last, so, permute
        x = x.permute([0,2,3,1]).reshape([batch,-1,x.shape[1]]) # [W*W, 64]

        for j in range(len(self.dense)):
            x = self.dense[j](x) 
            if j != len(self.dense)-1:
                x = torch.nn.functional.gelu(x)

        #x = x.to(torch.float32)

        do_radial_weight = False

        if do_radial_weight:
            # Weigh the pixels by their distance from the center of the image.
            r14 = torch.arange(W)-((W-1)/2)
            rx = r14[:,None]
            ry = r14[None, :]
            r = (rx*rx+ry*ry)/((0.5*W)**2)
            radial_weight = torch.exp(-r).reshape([1,-1,1]).to(x.device).to(x.dtype)
        else:
            dim = 256
            while dim>=W*2:
                dim = dim // 2
                kps_layer = torch.nn.functional.avg_pool2d(kps_layer, kernel_size=2, stride=2)
                alpha_layer = torch.nn.functional.avg_pool2d(alpha_layer, kernel_size=2, stride=2)
                #kps_layer = torch.nn.functional.interpolate(kps_layer, size=(dim, dim), mode='bilinear', antialias=False)
                #alpha_layer = torch.nn.functional.interpolate(alpha_layer, size=(dim, dim), mode='bilinear', antialias=False)
            dW = (dim-W)//2
            kps_layer = kps_layer[:, :, dW:dW+W, dW:dW+W]
            alpha_layer = alpha_layer[:, :, dW:dW+W, dW:dW+W]
            #kps_layer = torch.nn.functional.interpolate(kps_layer, size=(W, W), mode='bilinear', antialias=False)
            #alpha_layer = torch.nn.functional.interpolate(alpha_layer, size=(W, W), mode='bilinear', antialias=False)
            #print(kps_layer[0].cpu().numpy())

            kps_weight = 0.1 + 0.9*(kps_layer > 0.0).to(x.dtype)
            alpha_weight = (alpha_layer > 0.0).to(x.dtype)

            support_weight = (kps_weight*alpha_weight).to(x.dtype).reshape([batch, -1, 1])

        if self.do_attn_2:
            # Instead of computing an indiscriminate mean, we generate two channels: information and weight.
            weight = torch.softmax(x[:,:,1:2], axis=1) # [batch, W*W, 1]
            #x = x * weight * radial_weight # [batch, W*W]
            x = torch.sum(x * weight * support_weight, dim=1, keepdim=True) / torch.sum(weight * support_weight, dim=1, keepdim=True)
        else:
            x = torch.sum(x * support_weight, dim=1, keepdim=True) / torch.sum(support_weight, dim=1, keepdim=True)
            #x = torch.mean(x, dim=1, keepdim=True) # Average score
        x = x[:,0,0]
        #x = self.dense3(x) + 4.0
        x = x * 10.0 + 4.0

        return x

def emu_softmax(x):
    # For unclear reason, attempting to use pytorch softmax gives me a mysterious error:
    # "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.cuda.FloatTensor [16, 42, 1024]], which is output 0 of SoftmaxBackward0, is at version 1; expected version 0 instea"
    x -= torch.max(x, dim=2, keepdim=True).values
    x = torch.exp(x)
    x = x / torch.sum(x, dim=2, keepdim=True)
    return x

class FaceKeypointer(nn.Module):
    def __init__(self, dense_count, out_channels_cap, out_channels_mult, opts, kp_count):
        super().__init__()
        # input: 256x256x4
        in_channels = 12
        out_channels = 12

        #out_channels_mult = 4.0
        #out_channels_cap = 64
        conv_count = 7
        #dense_count = 2
        convs = []
        downlns = []

        do_attn = ("attn" in opts)
        do_attn_v2 = ("attn_v2" in opts)
        do_ln_down = ("ln_down" in opts)
        do_ln_up = ("ln_up" in opts)
        do_dense_up = not ("conv_up" in opts)
        do_bypass = not ("no_bypass" in opts)

        self.do_2x_up = ("2x_up" in opts)
        self.do_embed = ("embed" in opts)
        self.do_ln_down = do_ln_down
        self.do_ln_up = do_ln_up
        self.do_dense_up = do_dense_up
        self.do_bypass = do_bypass
        self.kp_count = kp_count
        self.use_bf16 = True
        self.dense_width_mult = 2.0

        self.do_softmax = False
        if "softmax" in opts:
            self.do_softmax = True

        w = 0
        down_dimensions = []
        for j in range(conv_count):
            convs.append(ConvAttnLayer(in_channels=in_channels, out_channels=out_channels, do_attn = do_attn, do_attn_v2 = do_attn_v2 and (j>=3), padding='same'))
            if do_ln_down:
                #downlns.append(nn.LayerNorm([out_channels, 256//(2**j), 256//(2**j)])) # try GroupNorm?
                downlns.append(nn.GroupNorm(1, out_channels, affine=False))
            down_dimensions.append(out_channels)
            if j >= 5:
                w += out_channels
            in_channels = out_channels
            out_channels = min(max(out_channels, int(out_channels_mult * math.pow(2.0, j))), out_channels_cap)

        self.convs = nn.ModuleList(convs)
        if do_ln_down:
            self.downlns = nn.ModuleList(downlns)

        self.upscale_conv = nn.Conv2d(1, 1, kernel_size=3, padding='same', bias=False)

        dense = []

        dense_width = min(int(out_channels_mult * math.pow(2.0, conv_count-1)), out_channels_cap)
        dense_width_inner = int(dense_width * self.dense_width_mult)

        in_channels = w
        for j in range(dense_count):
            out_channels = dense_width if (j==dense_count-1) else dense_width_inner
            dense.append(nn.Linear(in_channels, out_channels))
            in_channels = out_channels
        self.dense = nn.ModuleList(dense)

        self.visibility_estimator = nn.Linear(in_channels, kp_count)

        # upsampling convolutions

        out_channels = in_channels
        upconvs = []
        uplns = []

        coord_embeddings = []

        out_transforms = []
        softmax_layers = []
        for j in range(conv_count-2):
            bypass = down_dimensions[conv_count-2-j]
            if j==0:
                up_width = dense_width
            else:
                up_width = max(bypass, kp_count*2)

            if j==conv_count-3:
                out_channels = kp_count
            else:
                out_channels = max(down_dimensions[conv_count-3-j], kp_count*2)

            if self.do_bypass:
                in_channels = bypass + up_width
            else:
                in_channels = up_width
            if j>=2 and self.do_embed:
                in_channels += 22
            if do_dense_up:
                # Strictly speaking, this is the same as a 1x1 convolution
                upconvs.append(nn.Linear(in_channels, out_channels))
            else:
                upconvs.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding='same'))
            if self.do_2x_up:
                if do_dense_up:
                    # Strictly speaking, this is the same as a 1x1 convolution
                    upconvs.append(nn.Linear(out_channels, out_channels))
                else:
                    upconvs.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding='same'))
            if do_ln_up:
                #uplns.append(nn.LayerNorm([out_channels, 2**(j+2), 2**(j+2)]))
                uplns.append(nn.GroupNorm(1, out_channels, affine=False))
            if j!=conv_count-3:
                out_transforms.append(nn.Linear(out_channels, kp_count))
            if self.do_softmax:
                softmax_layers.append(nn.Softmax(dim=2))

        self.upconvs = nn.ModuleList(upconvs)
        if do_ln_up:
            self.uplns = nn.ModuleList(uplns)
        if self.do_softmax:
            self.softmax_layers = nn.ModuleList(softmax_layers)
        self.out_transforms = nn.ModuleList(out_transforms)

    def forward(self, x):
        x = x.to(torch.float32) / 256.
        x = x.permute(0, 3, 1, 2)
        x = log_scale_hsv_2(x)

        if self.use_bf16:
            x = x.to(torch.bfloat16)

        #x = torch.stop_gradient(x)
        dense_input = []
        bypass_layers = []

        conv_count = len(self.convs)
        for j in range(len(self.convs)):
            #print(j, x.shape)
            x = self.convs[j](x)
            if self.do_ln_down:
                x = self.downlns[j](x)
            x = torch.nn.functional.gelu(x)
            bypass_layers.append(x)
            #print("bypass", j, x.shape)
            if j >= 5:
                dense_input.append(torch.mean(x, axis=(2,3)))

        dense_input = torch.concatenate(dense_input, axis=1)

        #print("dense_input", dense_input.shape)
        x = dense_input

        for j in range(len(self.dense)):
            x = self.dense[j](x)
            #print(" => ", x.shape)
            if j != len(self.dense)-1:
                x = torch.nn.functional.gelu(x)

        vis_est = self.visibility_estimator(x)
        vis_est = torch.tanh(vis_est) * 0.5 + 0.5

        x = x[:,:,None,None]
        shift = x[:, -6:, :, :] * 0.1
        #global_state = x[:,-4:,:,:]
        #preds = x[:, -12:-9, 0, 0]
        x = x.repeat(1,1,2,2)
        #print(x.shape)

        output_stack = []

        n_up = len(self.upconvs)
        if self.do_2x_up:
            n_up = n_up // 2

        for j in range(n_up):
            #x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', antialias=False)
            x = torch.repeat_interleave(x, 2, dim=2)
            x = torch.repeat_interleave(x, 2, dim=3)
            sh = x.shape
            x = x.reshape([-1, 1, sh[-2], sh[-1]])
            x = self.upscale_conv(x)
            x = x.reshape(sh)

            if j>=2 and self.do_embed:
                #dim = 2**(j+2)
                
                xcoord = torch.arange(x.shape[3], device=x.device)[None,None,None,:] * ( 1. / x.shape[2])
                ycoord = torch.arange(x.shape[2], device=x.device)[None,None,:,None] * ( 1. / x.shape[2])

                xcoord_ = xcoord*(1.+shift[:,0:1,:,:]) + ycoord*shift[:, 1:2, :, :] + shift[:,2:3,:,:]
                ycoord_ = -xcoord*shift[:, 3:4, :, :] + ycoord*(1.+shift[:, 4:5, :, :]) + shift[:,5:6,:,:]
                xcoord = xcoord_
                ycoord = ycoord_
                dim = 1.
                xs = torch.sin(xcoord*math.pi/dim)
                xs2 = torch.sin(xcoord*2*math.pi/dim)
                xs4 = torch.sin(xcoord*4*math.pi/dim)
                xs6 = torch.sin(xcoord*6*math.pi/dim)
                xs8 = torch.sin(xcoord*8*math.pi/dim)
                xc = torch.cos(xcoord*math.pi/dim)
                xc2 = torch.cos(xcoord*2*math.pi/dim)
                xc4 = torch.cos(xcoord*4*math.pi/dim)
                xc6 = torch.cos(xcoord*6*math.pi/dim)
                xc8 = torch.cos(xcoord*8*math.pi/dim)
                ys = torch.sin(ycoord*math.pi/dim)
                ys2 = torch.sin(ycoord*2*math.pi/dim)
                ys4 = torch.sin(ycoord*4*math.pi/dim)
                ys6 = torch.sin(ycoord*6*math.pi/dim)
                ys8 = torch.sin(ycoord*8*math.pi/dim)
                yc = torch.cos(ycoord*math.pi/dim)
                yc2 = torch.cos(ycoord*2*math.pi/dim)
                yc4 = torch.cos(ycoord*4*math.pi/dim)
                yc6 = torch.cos(ycoord*6*math.pi/dim)
                yc8 = torch.cos(ycoord*8*math.pi/dim)
                xcoord = torch.concatenate([xcoord, xs, xs2, xs4, xs6, xs8, xc, xc2, xc4, xc6, xc8], axis=1).to(x.dtype)
                ycoord = torch.concatenate([ycoord, ys, ys2, ys4, ys6, ys8, yc, yc2, yc4, yc6, yc8], axis=1).to(x.dtype)
                #print(x.shape, xcoord.shape, ycoord.shape)
                #x = torch.concatenate([x, xcoord.repeat(x.shape[0],1,x.shape[2],1), ycoord.repeat(x.shape[0],1,1,x.shape[3])], axis=1)
                x = torch.concatenate([x, xcoord, ycoord], axis=1)
                """
                x = torch.concatenate([x, self.coord_embeddings[j].repeat(x.shape[0],1,1,1)], axis=1)
                """
            #print(j, x.shape, bypass_layers[conv_count-2-j].shape)
            if self.do_bypass:
                x = torch.concatenate([x, bypass_layers[conv_count-2-j]], axis=1)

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

            if self.do_ln_up:
                if j < len(self.upconvs)-1:
                    x = self.uplns[j](x)
            x = torch.nn.functional.gelu(x)

            if j < len(self.upconvs)-1:
                sh = x.shape
                xt = x.permute([0,2,3,1]).reshape([-1, sh[1]])
                xt = self.out_transforms[j](xt)
                xt = xt.reshape([sh[0], sh[2], sh[3], -1]).permute([0,3,1,2])
                xt = torch.nn.functional.gelu(xt)
                if self.do_softmax:
                    sh = xt.shape
                    #xt = self.softmax_layers[j](xt.reshape([sh[0], sh[1], -1])).reshape(sh)
                    xt = emu_softmax(xt.reshape([sh[0], sh[1], -1])).reshape(sh)
                output_stack.append(xt)
            else:
                if self.do_softmax:
                    sh = x.shape
                    #x = self.softmax_layers[j](x.reshape([sh[0], sh[1], -1])).reshape(sh)
                    x = emu_softmax(x.reshape([sh[0], sh[1], -1])).reshape(sh)
                output_stack.append(x)

        """
        if self.do_softmax:
            output_stack2 = [None]*len(output_stack)
            os1 = [None]*len(output_stack)
            #os2 = []
            for j in range(len(output_stack)):
                sh = output_stack[j].shape
                os1[j] = output_stack[j].reshape([sh[0], sh[1], -1]).clone()
                output_stack2[j] = os1[j].softmax(dim=2).reshape(sh)
            return output_stack2
        else:
        #x = x.permute(0,2,3,1)
        """
        return output_stack, vis_est



def convert_keypoints(kps):
    # input is np.array([N, W, 3], float32)
    N = kps.shape[0]
    W = kps.shape[1]
    output = []
    visibility = np.zeros([N, W], dtype=np.float32)
    for i in range(2,7):
        output.append(np.zeros([N,W,2**i,2**i,2], dtype=np.float32))
    #output = np.zeros([N,W,64,64,2], dtype=np.float32)
    for i in range(N):
        for j in range(W):
            wt = kps[i,j,2]
            if wt<0.001:
                continue # in future, use this as a 'negative training point': weight 0 means the keypoint is not visible.
                # At present though many samples are missing visible keypoints.
            visibility[i,j] = 1.0
            for k in range(2,7):
                dim = 2**k
                subres = 256./dim
                ix = int(math.floor((kps[i,j,0]+0.5*subres)/subres))
                iy = int(math.floor((kps[i,j,1]+0.5*subres)/subres))

                ry = np.arange(dim)[:,None]
                rx = np.arange(dim)[None,:]
                output[k-2][i,j,:,:,1] = np.where((rx-ix)**2 + (ry-iy)**2 >= 4, wt/(dim*dim), 0.0)
                if ix>=0 and iy>=0 and ix<dim and iy<dim:
                    output[k-2][i,j,iy,ix,0] = 1
                    output[k-2][i,j,iy,ix,1] = wt #np.sum(output[k-2][i,j,:,:,1])
    return output, visibility

def keypointer_to_xy(output, flags=0):
    W = output[0].shape[1]
    """
    RESULTS:
    * Using bilinear instead of nearest: significantly worse (e.g. 0.229 -> 0.155)
    * Dilation: worse (0.229 -> 0.206)
    * Multiplying instead of adding: worse (0.229 -> 0.194)
    """
    vprev = None
    for k in range(2 if (flags & 8) else 0, 4):
        v = output[k]
        if vprev is not None:
            #v += vprev
            if flags & 4:
                v *= vprev
            else:
                v += vprev
        if flags & 1:
            v = torch.nn.functional.interpolate(v, scale_factor=2, mode='bilinear', antialias=False)
            #v = torch.nn.functional.interpolate(v, scale_factor=2, mode='linear', antialias=False)
        else:
            #v = torch.nn.functional.interpolate(v, scale_factor=2, mode='nearest', antialias=False)
            v = torch.repeat_interleave(v, 2, dim=2)
            v = torch.repeat_interleave(v, 2, dim=3)
        if flags & 2:
            pad = torch.nn.functional.pad(v, (1,1,1,1,0,0,0,0))
            v = torch.maximum(v, pad[:,:,1:-1, :-2])
            v = torch.maximum(v, pad[:,:,1:-1, 2:])
            v = torch.maximum(v, pad[:,:, :-2,1:-1])
            v = torch.maximum(v, pad[:,:, 2:,1:-1])
        #print(flags, k, output[k].shape)
        if flags & 16:
            v *= 0.5
        vprev = v

    if flags & 4:
        v = v*output[4]
    else:
        v = v+output[4]


    predictions = torch.argmax(v.reshape([v.shape[0], W, 64*64]), axis=2).detach().cpu().numpy()
    predictions_x = (predictions % 64)
    predictions_y = (predictions // 64)

    refine = True

    # refine=True, 0: 52.07%   55.48%
    # refine=True, 2: 49.67%   57.23%

    # refine=False, -1: 52.30%
    # refine=False, 0: 52.42%   56.02%
    # refine=False, 1: 51.37%   56.76%
    # refine=False, 2: 49.43%   56.96%

    # Flipped input:

    # 0: 48.97
    # 1: 48.93
    # 2: 48.27

    if refine:
        #v = torch.nn.functional.pad(v, (1,1,1,1,0,0,0,0), mode='constant')
        v = v.detach().cpu().numpy()
        v = np.pad(v, ((0,0),(0,0),(1,1),(1,1)), mode='constant')

        # Q: If v.shape is [1, 46, 66, 66] and predictions_x/predictions_y is [1,46], how do I index into v to get the right values? I expect v00 to have shape [1,46].

        v00 = v[np.arange(v.shape[0])[:,None], np.arange(v.shape[1])[None,:],predictions_y+1, predictions_x+1]
        v0p = v[np.arange(v.shape[0])[:,None], np.arange(v.shape[1])[None,:],predictions_y+1, predictions_x+2]
        v0m = v[np.arange(v.shape[0])[:,None], np.arange(v.shape[1])[None,:],predictions_y+1, predictions_x]
        vp0 = v[np.arange(v.shape[0])[:,None], np.arange(v.shape[1])[None,:],predictions_y+2, predictions_x+1]
        vm0 = v[np.arange(v.shape[0])[:,None], np.arange(v.shape[1])[None,:],predictions_y, predictions_x+1]

        #print(v.shape, predictions_x.shape, v00.shape)
        predictions_x = predictions_x.astype(float)
        predictions_y = predictions_y.astype(float)

        predictions_x += (v0p - v0m) / (v00+v0p+v0m)
        predictions_y += (vp0 - vm0) / (v00+vp0+vm0)

        predictions = np.stack([predictions_x, predictions_y], axis=2)
        return 2+4*predictions
    else:
        predictions = np.stack([predictions_x, predictions_y], axis=2)
        return 2+4*predictions

#
# Inputs:
#
# data: (N, 256, 256, 4) uint8
# labels: a list of 5 tensors of shape [N, W, 4, 4, 2], [N, W, 8, 8, 2], ..., [N, W, 64, 64, 2], 
#    where the 1st channel is one-hot (set to 1 if and only if it is the correct location), and the 2nd channel is the weight
#    (it is set to 0 for points just next to the correct location - so as not to penalize small deviations - and nonzero elsewhere.)
# true_answers is a np.array of shape [N, W, 3].
# kp_idx_mapper is a W->W mapping (e.g. if we flip the image, nose_l becomes nose_r)
def random_flip(data, labels, true_answers, kp_idx_mapper, prob = 0.5):
    N = data.shape[0]
    W = data.shape[1]

    torch_kp_idx_mapper = torch.tensor(kp_idx_mapper).to("cuda")

    np_flip = np.random.random([data.shape[0]]) > prob
    flip = torch.tensor(np_flip).to("cuda")

    # Flip the image itself along the x-axis.
    data = torch.where(flip[:,None,None,None], torch.flip(data, dims=[2]), data)

    if labels is not None:
        new_labels = [None,None,None,None,None]
        for k in range(5):
            new_labels[k] = torch.where(flip[:,None,None,None,None], torch.flip(labels[k][:,torch_kp_idx_mapper], dims=[3]), labels[k])
    else:
        new_labels = None

    true_answers[:,:,0] = np.where(np_flip[:,None], 255-true_answers[:,:,0], true_answers[:,:,0])

    true_answers = np.where(np_flip[:,None,None], true_answers[:,kp_idx_mapper,:], true_answers[:,:,:])

    return data, new_labels, true_answers



# 4,8,16,32,64
def apply_keypointer(model, face):
    batch_size = 1
    if isinstance(face, np.ndarray):
        face = torch.from_numpy(face.reshape([1,256,256,4])).to('cuda')
    if model.use_bf16:
        face = face.to(torch.bfloat16)
    output, visibility = model(face)
    output = [x.to(torch.float32) for x in output]
    visibility = visibility.to(torch.float32).detach().cpu().numpy()
    predictions = keypointer_to_xy(output)
    W = predictions.shape[0]
    #print(predictions.shape, visibility.shape)
    #weights = output[1].detach().cpu().numpy().reshape([W,1])
    retval = np.concatenate([predictions.astype(float), visibility[:,:,None]], axis=2)
    #print(retval)
    return retval


def train_face_keypointer(data, kpnames, option):
    # data is tuple:
    # data[0] is np.array([N, 256, 256, 3], uint8) - faces
    # data[1] is np.array([N, W, 3], float32) - known keypoints
    # W is the number of currently supported keypoints
    #  In each batch element:
    #  [..., 0] - x-coordinate (0..255)
    #  [..., 1] - y-coordinate (0..255)
    #  [..., 2] - weight (0..1)
    # Currently the model is designed to output (batch, 64, 64, W)
    # def __init__(self, do_attn, do_attn_v2, do_embed, do_ln_down, do_ln_up, do_dense_up):

    #torch.autograd.set_detect_anomaly(True)
    N = data[0].shape[0]
    batch_size = 16
    if N % batch_size:
        data = [data[0][:N-(N%batch_size)], data[1][:N-(N%batch_size)]]
        N -= N%batch_size
    W = data[1].shape[1]
    kps, kpvis = convert_keypoints(data[1])
    holdout = (N//10)
    #holdout -= holdout % batch_size
    train_set = N - holdout
    train_set -= (train_set % batch_size)
    print("Train set:", train_set)


    kp_idx_mapper = np.zeros([W],dtype=int)
    for k in range(W):
        if kpnames[k].endswith('_l'):
            kp_idx_mapper[k] = kpnames.index(kpnames[k][:-2]+'_r')
        elif kpnames[k].endswith('_r'):
            kp_idx_mapper[k] = kpnames.index(kpnames[k][:-2]+'_l')
        else:
            kp_idx_mapper[k] = k

    high_tolerance = ['zygomatic_l','zygomatic_r','parietal_l','parietal_r','forehead_center','forehead_top','skull_top','skull_base','skull_back','hair_center']

    tol = np.array([(16 if (kpnames[j] in high_tolerance) else 8) for j in range(W)], dtype=np.float32)
    tol = tol[None,:] # [1,W]


    option = int(option)
    params = [        [4, 64, 8.0, []],
        [4, 64, 8.0, ["conv_up"]],
        [4, 64, 8.0, ["2x_up"]], # 2
        [4, 64, 8.0, ["attn"]],  # 3
        [4, 64, 8.0, ["attn_v2"]],
        [4, 64, 8.0, ["softmax"]],
        [4, 64, 8.0, ["ln_down"]], # 6
        [4, 64, 8.0, ["ln_up"]],
        [4, 64, 8.0, ["embed"]],

        [4, 64, 8.0, ["softmax","ln_down","ln_up"]],
        [4, 64, 8.0, ["softmax","ln_down","ln_up","no_bypass"]],
        [4, 64, 8.0, ["softmax","ln_down","ln_up","embed"]], # 11

        [2, 64, 8.0, ["softmax","ln_down","ln_up","embed"]], # 12
        [6, 64, 8.0, ["softmax","ln_down","ln_up","embed"]],
        [4, 64, 16.0, ["softmax","ln_down","ln_up","embed"]],
        [4, 64, 8.0, ["softmax","ln_down","ln_up","embed", "attn_up"]],

        [4, 64, 8.0, ["softmax","ln_down","ln_up"]], # 16
        [8, 64, 8.0, ["softmax","ln_down","ln_up","embed"]], # 17
        [4, 128, 16.0, ["softmax","ln_down","ln_up","embed"]], # 18
        [4, 64, 8.0, ["softmax"]], # 19
    ]


    for param in params[option:option+1]:
        print(param)
        bf16 = False

        model = FaceKeypointer(*param, W).to("cuda")
        model.use_bf16 = bf16
        if bf16:
            model = model.to(torch.bfloat16)
        total_params = 0
        for name, pp in model.named_parameters():
            if pp.requires_grad:
                num_params = pp.numel()
                total_params += num_params
                print(f"Name: {name}, Shape: {pp.shape}, Trainable: {pp.requires_grad}, Params: {num_params}")
        print(f"Total trainable parameters: {total_params}")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
        #criterion = nn.MSELoss()

        model.train()
        t1 = time.time()
        for epoch in range(401):  # Number of epochs
            total_loss = 0.0
            total_visibility_loss = 0.0
            total_visibility_loss_count = 0.0
            total_accuracy = np.zeros([2], dtype=np.float32)
            holdout_accuracy = np.zeros([2], dtype=np.float32)
            holdout_accuracy_detailed = np.zeros([W,2], dtype=int)
            for i in range(0, N, batch_size):
                optimizer.zero_grad()

                faces = torch.from_numpy(data[0][i:i+batch_size]).to('cuda')
                labels = [torch.from_numpy(kps[k][i:i+batch_size]).to('cuda') for k in range(5)]
                true_answers = data[1][i:i+batch_size]

                face = faces[0].cpu().numpy()
                for k in range(W):
                    if true_answers[0,k,2]>0.001:
                        if kpnames[k].endswith("_l"):
                            color=(0,0,255,255)
                        elif kpnames[k].endswith("_r"):
                            color=(255,0,0,255)
                        else:
                            color=(0,255,0,255)
                        y=int(true_answers[0,k,1])
                        x=int(true_answers[0,k,0])
                        face[y,x,:] = color

                #print(labels[1][0,0])
                cv.imshow("Aligner", cv.resize(face,(512,512)))
                c=cv.waitKey(-1)
                if c==27:
                    exit(0)

                faces, labels, true_answers = random_flip(faces, labels, true_answers, kp_idx_mapper)

                face = faces[0].cpu().numpy()
                for k in range(W):
                    if true_answers[0,k,2]>0.001:
                        if kpnames[k].endswith("_l"):
                            color=(0,0,255,255)
                        elif kpnames[k].endswith("_r"):
                            color=(255,0,0,255)
                        else:
                            color=(0,255,0,255)
                        y=int(true_answers[0,k,1])
                        x=int(true_answers[0,k,0])
                        face[y,x,:] = color

                print(labels[1][0,0])
                cv.imshow("Aligner", cv.resize(face,(512,512)))
                c=cv.waitKey(-1)
                if c==27:
                    exit(0)


                output, vis = model(faces)
                output = [x.to(torch.float32) for x in output]
                vis = vis.to(torch.float32)

                loss = 0.0
                for k in range(5):
                    expect = labels[k]
                    error = output[k]-expect[...,0]
                    weight = expect[...,1]
                    loss += torch.sum((error**2) * weight)

                vis_loss = torch.sum((vis-torch.from_numpy(kpvis[i:i+batch_size]).to('cuda'))**2)

                """
                expect = torch.from_numpy(kps[4][i:i+batch_size]).to('cuda')
                error = output[4]-expect[...,0]
                weight = expect[...,1]
                loss = torch.sum((error**2) * weight)
                """

                #loss = criterion(output, train_set[1][i:i+batch_size])

                #loss = loss.to(torch.bfloat16)
                #regularizer = regularizer.to(torch.bfloat16)
                total_loss += loss.item()
                total_visibility_loss += vis_loss.item()
                total_visibility_loss_count += W*batch_size
                loss = loss + vis_loss
                #regularizer_loss += regularizer.item()
                known_answers = (true_answers[:,:,2]>0.001)

                predictions = keypointer_to_xy(output, flags=0)
                predictions_x = predictions[:,:,0]
                predictions_y = predictions[:,:,1]
                correct = (np.abs(predictions_x-true_answers[:,:,0])<=tol) & (np.abs(predictions_y-true_answers[:,:,1])<=tol) & known_answers
                total_accuracy[0] += np.sum(correct)
                total_accuracy[1] += np.sum(known_answers)
                if i>=train_set:
                    holdout_accuracy[0] += np.sum(correct)
                    holdout_accuracy[1] += np.sum(known_answers)
                    #s1 = np.sum(correct, axis=0)
                    #s2 = np.sum(known_answers, axis=0)
                    #holdout_accuracy_detailed[:,0] += s1
                    #holdout_accuracy_detailed[:,1] += s2
                else:
                    loss.backward()
                    optimizer.step()

            #exit(0)
            if not (epoch % 20):
                t2 = time.time()
                print(epoch, total_loss, total_visibility_loss / total_visibility_loss_count, total_accuracy[0] / total_accuracy[1], holdout_accuracy[0] / holdout_accuracy[1], t2-t1)
                t1 = t2
            #if not (epoch % 40):
            #    for k in range(W):
            #        if holdout_accuracy_detailed[k,1]>0:
            #            print(f"Keypoint {kpnames[k]}: holdout accuracy {holdout_accuracy_detailed[k,0]/holdout_accuracy_detailed[k,1]:.3f} ({holdout_accuracy_detailed[k,0]}/{holdout_accuracy_detailed[k,1]})")
            scheduler.step()
            if not (epoch % 10):
                torch.save(model.state_dict(), 'face_keypointer' + str(param) + '.pth')
