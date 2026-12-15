import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# film = np.zeros((5, 5))
# print(film)

# film[2, 3] = 1
# print(film)

crystals = np.random.random((5000, 5000))
#print(crystals)

random_number = np.random.random(1000)

exposure = np.linspace(0, 1, 5000)
activated = crystals < exposure
# print(activated)
# print(np.sum(activated))
# plt.imshow(activated, cmap='gray_r')
# plt.show()

# blocks = activated.reshape(1000, 5, 1000, 5)
# scanned = blocks.mean(axis=(1, 3))
# print(scanned.shape)
# plt.imshow(scanned, cmap='gray_r')
# plt.show()

photo = ImageOps.exif_transpose(Image.open('test_photo.jpg'))
# print(photo.size)
smaller = photo.resize((600, 800))
gray_photo = smaller.convert('L')
pixels = np.array(gray_photo)
pixels = pixels / 255
grain_size = 10 

expanded = np.repeat(pixels, grain_size, axis =0)
expanded1 = np.repeat(expanded, grain_size, axis =1)
# print(expanded1.shape)

print(pixels.shape)
crystals2 = np.random.random((expanded1.shape))
activated2 = crystals2 < expanded1
# plt.imshow(activated2, cmap= 'gray_r')
# plt.show()

blocks2 = activated2.reshape(
    pixels.shape[0], grain_size, 
    pixels.shape[1], grain_size)
scanned2 = blocks2.mean(axis=(1, 3))
# print(scanned2.shape)
plt.imshow(scanned2, cmap='gray')
plt.show()
