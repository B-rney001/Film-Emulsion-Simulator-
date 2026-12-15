import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

photo = ImageOps.exif_transpose(Image.open('test_photo.jpg'))
smaller = photo.resize((600, 800))
colour_photo = smaller.convert('RGB')
pixels = np.array(colour_photo)
pixels = pixels / 255
grain_size = 10 

expanded = np.repeat(pixels, grain_size, axis =0)
expanded1 = np.repeat(expanded, grain_size, axis =1)

sizes = np.random.normal(1, 0.5, expanded1.shape)
while np.sum(sizes <= 0) > 0: 
    sizes[sizes <= 0] = np.random.normal(1, 0.5, np.sum(sizes <= 0))

activation_probability = np.clip(expanded1 * sizes, 0, 1) 

print(pixels.shape)
crystals2 = np.random.random((expanded1.shape))
activated2 = crystals2 < activation_probability

blocks2 = activated2.reshape(
    pixels.shape[0], grain_size, 
    pixels.shape[1], grain_size,
    3)
scanned2 = blocks2.mean(axis=(1, 3))

plt.imshow(scanned2)
plt.show()
