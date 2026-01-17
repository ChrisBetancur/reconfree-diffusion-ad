from diffusers import StableDiffusionPipeline
import torch

def logs_tokenizer(text_input):
    ids  = text_input.input_ids
    mask = text_input.attention_mask

    print("pad_token_id:", pipe.tokenizer.pad_token_id)
    print("eos_token_id:", pipe.tokenizer.eos_token_id)
    print("bos_token_id:", pipe.tokenizer.bos_token_id)

    for i in range(len(prompt)):
        real_len = int(mask[i].sum().item())  # number of non-padding token positions
        print(f"\nPrompt {i}: real_len={real_len}, final_size={ids.shape[1]}")
        print("real token ids:", ids[i, :real_len])
        print("pad token ids :", ids[i, real_len:])


model_id = "runwayml/stable-diffusion-v1-5"

# We fix the commit to the "sd-legacy commited on Sep 6, 2024"
# We fix the version of stable-diffusion-v1-5 to ensure reproducibility
revision = "f03de327dd89b501a01da37fc5240cf4fdba85a1" 

'''
UNet2DConditionModel downloads the model weights+config from the hugging face hub that instantiates 
that PyTorch module. 

Params:

model_id: Hugging Face Hub repository ID (string)
revision: A specific version/commit hash of that specific repsository of model_id
torch_dtype: Float 16 is used instead of float32 because it will use less computationally expensive

Important Components of Model:
1. model.unet: The neural network (UNet2DConditionModel) that predicts the noise in the current latent at timestep t, 
    conditioned on text embeddings.
2. model.vae: Compresses images into latents (encode) and reconstructs images from latents (decode).
3. model.tokenizer: Converts a text prompt string into token IDs the text encoder can process.
4. model.text_encoder: Converts token IDs into text embeddings that condition the denoising.
5. model.scheduler: Defines the time.
'''
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    revision=revision,
    torch_dtype="float16", 
)

torch_device = "cpu"

pipe.to(torch_device)

prompt = ["a photo of a powerlifter deadlifting 500kg"]
height = 512  # default height of Stable Diffusion
width = 512  # default width of Stable Diffusion
num_inference_steps = 25  # Number of denoising steps
guidance_scale = 7.5  # Scale for classifier-free guidance
generator = torch.Generator(device=torch_device).manual_seed(seed)  # Seed generator to create the initial latent noise
batch_size = len(prompt)

'''
pipe.tokenizer turns the prompt into a string of token IDs in a consistent fixed shape so the text encoder can consume it.
A prompt is a sequence of tokens (often ~5-30 tokens). The maximum amount of tokens a prompt can be represented by is 77.
Since we will ensure its conssitent, we will with padding the tokens space not used, so for every prompt, it will be represented by 77 tokens.

Params:

1. prompt: The raw string you want to encode.
2. padding="max_length": Pads shorter sequences up to a fixed length (max_length) becasue you get a fixed tensor shape
    everytime so we should match the the text encoders expectations. This means that if we pass 3 prompts, we will produce 3 tokens + padding tokens.
3. truncation=True: If the tokenized prompt is longer than max_length, cut it off to fit.
4. return_tensors="pt": Returns output as pytorch tensors.

'''
text_input = pipe.tokenizer(
    prompt, 
    padding="max_length", 
    max_length=pipe.tokenizer.model_max_length, 
    truncation=True, 
    return_tensors="pt"
)

logs_tokenizer(text_input)


'''

text_input.input_ids: Is the token IDs produced by the tokenizer typically shaped (batch_size, seq_len).
    This means that if I pass a batch of prompts, input_ids will store the list of IDs for each prompt.
to(torch_device): Moves the token ID tensor to the same devide as the model (cuda or cpu).

Because we pass padding tokens therefore, we want to get only the embeddings that match the tokens actually passed.
So we need to keep in mind the size of the text prompt lists pass to ensure we get the text embedding that actually matter.

Therefore for each prompt will have 77 tokens which will be converted into 77 embeddings. These embeddings are each a 2D matrix therefore the final textembedding is a 
3D matrix.
'''

# We disble gradient computation because we are not training, therefore not necessary to use (it will potentially improve efficiency).
with torch.no_grad():
    # 3D text embedding is located in [0]
    output = pipe.text_encoder(text_input.input_ids.to(torch_device))
    text_embeddings = output[0]

'''
Gets the max length of the list of tokens that represents a prompt.
'''
max_length = text_input.input_ids.shape[-1]

'''
In stable diffusion, we compute two noises:
1. Unconditional: What noise do you think is here if I give you no prompt?
2. Conditional: What noise do you think is here if I give you a prompt?

There difference between these two noises are computed and the predicted noise will be:
unconditional + s(conditional - unconditional) where s is a guidance scale where it dictates the influence the condition prompt will have.

If s=0: ignore prompt => unconditional.
If s=1: use conditional model output only with no extra guidance of the noise with no prompt.
If s > 1: amplifies the prompt's influence.

With guidance (s != 0), each real prompt is pairs with an unconditional "empty prompt" so the UNet can produce the noise predictions
for both conditional and unconditional at each timestep. As a result, the conditioning embedding are doubled such that
the conditional embedding is concatenated with the unconditional.

'''

uncond_input = pipe.tokenizer(
    [""] * batch_size, 
    padding="max_length", 
    max_length=max_length, 
    return_tensors="pt"
)

uncond_embeddings = pipe.text_encoder(uncond_input.input_ids.to(torch_device))[0]

text_embeddings = torch.cat([uncond_embeddings, text_embeddings])



'''

In text-to-image Stable diffusion, each prompt corresponds to one latent initialized as a 
pure Gaussian
noise in the VAE latent space. 
The sampler then runs the reverse-diffusion loop slowly reconstructing the image via its 
latent form.

'''

# IMPORTANT: use pipe.unet and pipe.vae, not free variables
latents = torch.randn(
    (batch_size, pipe.unet.config.in_channels, height // 8, width // 8),
    generator=generator,
    device=torch_device,
)

# This is for a proggress abr to know how far the loop has been run
from tqdm.auto import tqdm

'''

This is the reverse-diffusion sampling loop.

Scheduler will receive the number of timesteps we will inference and the loop iterates through them 
from noisy to less noisy.

At each timestep t, the code duplicates the current latents to batch them for classifier free guidance (CFG),
optionally rescales them in the way the scheduler expects, and then calls the UNet to predict the noise in the latent
(noise_pred).

It splits that pridiction into unconditional vs conditional halves, combines them using guidance scale to get a guided noise estimate,
and finally the scheduler uses that guided noise to update the latent.

'''

pipe.scheduler.set_timesteps(num_inference_steps)

for t in tqdm(pipe.scheduler.timesteps):
    # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
    latent_model_input = torch.cat([latents] * 2) # If we use CFG then we will have double amount of embedding for each prompt.
    # If we dont use CFG then comment out this code.

    latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, timestep=t)

    # predict the noise residual
    with torch.no_grad():
        noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

    # perform guidance
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    # compute the previous noisy sample x_t -> x_t-1
    latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

latents = 1 / 0.18215 * latents
with torch.no_grad():
    image = pipe.vae.decode(latents).sample

from PIL import Image

image = (image / 2 + 0.5).clamp(0, 1).squeeze()
image = (image.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
image = Image.fromarray(image)
image.show()

