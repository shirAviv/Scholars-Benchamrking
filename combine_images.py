from PIL import Image
path=r'C:\Users\shira\OneDrive - Bar Ilan University\research\scholars_benchmarking\paper\figures'

# Open images
imgs = [Image.open(x) for x in [path+"/figure1.jpg", path+"/figure2.jpg", path+"/figure3.jpg"]]

# Arrange them horizontally
widths, heights = zip(*(i.size for i in imgs))
total_width = sum(widths)
max_height = max(heights)

new_img = Image.new("RGB", (total_width, max_height))

x_offset = 0
for im in imgs:
    new_img.paste(im, (x_offset, 0))
    x_offset += im.width

new_img.save(path+"/combined.jpg")