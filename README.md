# Mini-DC-AE-Sana-1.1

Training a smaller AE decoder for Sana 0.6b.

## Training

* Converts ImageNet 256 px (500k subset) images to latent space using the original encoder
* Trains a smaller decoder to reconstruct the original images from the latent space
    * Single phase training, but with gradually increasing GAN loss.