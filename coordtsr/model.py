"""PVTv2-B2 segmentation with coordinate-aware token refinement."""
import torch
from torch import nn
from torch.nn import functional as F
from ._vendor.pvt import pvt_v2_b2
from ._vendor.ukan import KANBlock,D_ConvLayer
from .refinement import TokenSpatialRefinement
from .losses import loss_function

class CoordTSR(nn.Module):
    def __init__(self,use_text):
        super().__init__();self.use_text=use_text
        self.encoder=pvt_v2_b2()
        self.bridge4=nn.Conv2d(512,256,1)
        self.bridge3=nn.Conv2d(320,160,1)
        self.bridge2=nn.Conv2d(128,128,1)
        self.bridge1=nn.Conv2d(64,32,1)
        self.shallow=nn.Sequential(nn.Conv2d(3,16,3,stride=2,padding=1),nn.BatchNorm2d(16),nn.ReLU())
        self.decoder1=D_ConvLayer(256,160);self.decoder2=D_ConvLayer(160,128)
        self.decoder3=D_ConvLayer(128,32);self.decoder4=D_ConvLayer(32,16);self.decoder5=D_ConvLayer(16,16)
        self.dblock1=KANBlock(160);self.dblock2=KANBlock(128)
        self.dnorm1=nn.LayerNorm(160);self.dnorm2=nn.LayerNorm(128)
        self.coarse=TokenSpatialRefinement(160,768,64,(16,))
        self.middle=TokenSpatialRefinement(128,768,64,(32,))
        self.coarse.requires_grad_(use_text);self.middle.requires_grad_(use_text)
        self.auxiliary=nn.ModuleList([nn.Conv2d(160,1,1),nn.Conv2d(128,1,1)])
        self.final=nn.Conv2d(16,1,1)
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('image_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def token_block(self,feature,block,norm):
        b,c,h,w=feature.shape
        tokens=block(feature.flatten(2).transpose(1,2),h,w)
        return norm(tokens).transpose(1,2).reshape(b,c,h,w).contiguous()

    def forward(self,image,tokens,valid):
        e1,e2,e3,e4=self.encoder((image-self.image_mean)/self.image_std)
        out=self.bridge4(e4)
        out=F.interpolate(self.decoder1(out),e3.shape[-2:],mode='bilinear',align_corners=False)+self.bridge3(e3)
        coarse=self.token_block(out,self.dblock1,self.dnorm1)
        if self.use_text:coarse=self.coarse(coarse,tokens,valid)
        out=F.interpolate(self.decoder2(coarse),e2.shape[-2:],mode='bilinear',align_corners=False)+self.bridge2(e2)
        middle=self.token_block(out,self.dblock2,self.dnorm2)
        if self.use_text:middle=self.middle(middle,tokens,valid)
        out=F.interpolate(self.decoder3(middle),e1.shape[-2:],mode='bilinear',align_corners=False)+self.bridge1(e1)
        shallow=self.shallow(image)
        out=F.interpolate(self.decoder4(out),shallow.shape[-2:],mode='bilinear',align_corners=False)+shallow
        out=F.interpolate(self.decoder5(out),image.shape[-2:],mode='bilinear',align_corners=False)
        aux=[F.interpolate(head(feature),image.shape[-2:],mode='bilinear',align_corners=False)
             for head,feature in zip(self.auxiliary,(coarse,middle))]
        return dict(logits=self.final(out),auxiliary=aux)

    def objective(self,output,target):
        seg=loss_function(output['logits'],target)
        aux=torch.stack([loss_function(x,target) for x in output['auxiliary']]).mean()
        return seg+.2*aux,dict(seg_loss=seg.detach(),aux_loss=aux.detach())
