from enum import Enum, auto
from diffusers import StableDiffusionPipeline
import torch
'''

timesteps
guidance_scale
image_test_batch = []
image_size

'''

class ResidualDefinitionType (Enum):
    DEFAULT = auto()

class StableDiffusion_AD:
    def __init__(self,
                 image_test_batch: list, 
                 image_W: int, 
                 image_H: int,
                 timesteps: list,
                 max_timesteps: int, 
                 guidance_scale: float, 
                 residualDefinitionType: ResidualDefinitionType
                 ):
        self.m_image_test_batch = image_test_batch
        self.m_image_W = image_W
        self.m_image_H = image_H
        self.m_timesteps = timesteps
        self.m_max_timesteps = max_timesteps
        self.m_guidance_scale = guidance_scale
        self.m_residualDefinitionType = residualDefinitionType

        self.m_pipe = 