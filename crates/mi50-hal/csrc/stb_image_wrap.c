#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_GIF
#include "stb_image.h"
#include <stdlib.h>

unsigned char* mi50_stbi_load_from_memory(
    const unsigned char* buf,
    int len,
    int* x,
    int* y
) {
    int comp = 0;
    return stbi_load_from_memory(buf, len, x, y, &comp, 3);
}

void mi50_stbi_image_free(unsigned char* ptr) {
    if (ptr) stbi_image_free(ptr);
}
