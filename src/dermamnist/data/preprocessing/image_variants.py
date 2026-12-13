from dermamnist.data.preprocessing.color_constancy import shades_of_gray

IMAGE_VARIANTS = {
    "raw": lambda images: images,
    "shades_of_gray": shades_of_gray,
}
