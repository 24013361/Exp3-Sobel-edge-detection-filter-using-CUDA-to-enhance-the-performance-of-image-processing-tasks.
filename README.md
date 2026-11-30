# Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks.

<h3>NAME:DEEPAK KUMAR V</h3>
<h3>Reg.No:212224240029</h3>
<h3>EX. NO:3</h3>
<h3>DATE:23-11-2026</h3>
<h3>AIM:</h3>
<h1> <align=center> Sobel edge detection filter using CUDA </h3>
  Implement Sobel edge detection filtern using GPU.</h3>
Experiment Details:
  
## AIM:
  The Sobel operator is a popular edge detection method that computes the gradient of the image intensity at each pixel. It uses convolution with two kernels to determine the gradient in both the x and y directions. This lab focuses on utilizing CUDA to parallelize the Sobel filter implementation for efficient processing of images.

Code Overview: You will work with the provided CUDA implementation of the Sobel edge detection filter. The code reads an input image, applies the Sobel filter in parallel on the GPU, and writes the result to an output image.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
CUDA Toolkit and OpenCV installed.
A sample image for testing.

## PROCEDURE:
Tasks: 
a. Modify the Kernel:

Update the kernel to handle color images by converting them to grayscale before applying the Sobel filter.
Implement boundary checks to avoid reading out of bounds for pixels on the image edges.

b. Performance Analysis:

Measure the performance (execution time) of the Sobel filter with different image sizes (e.g., 256x256, 512x512, 1024x1024).
Analyze how the block size (e.g., 8x8, 16x16, 32x32) affects the execution time and output quality.

c. Comparison:

Compare the output of your CUDA Sobel filter with a CPU-based Sobel filter implemented using OpenCV.
Discuss the differences in execution time and output quality.

## PROGRAM:
```
!pip install git+https://github.com/andreinechaev/nvcc4jupyter.git
%load_ext nvcc4jupyter
```
```
!nvcc --version
```

```
%load_ext nvcc4jupyter
```

```
from pathlib import Path

file_path = Path('/absolute/path/to/luffy.jpg')
if file_path.exists():
    print("File exists!")
else:
    print("File does not exist!")
```

```
import os
print("Current Working Directory:", os.getcwd())
```

```
from google.colab import files
uploaded = files.upload()
```
```
from pathlib import Path

# Assuming the file is in the same directory as the notebook
file_path = Path('luffy.jpg')
if file_path.exists():
    print("File exists!")
else:
    print("File does not exist!")

```
```
pwd
ls /content/luffy.jpg
```
```
#ls -l /content/luffy.jpg
import cv2
image = cv2.imread('/content/luffy.jpg')
if image is None:
    print("Error: Image not found or unable to read the image.")
else:
    print("Image read successfully.")
```
```

%%writefile sobelEdgeDetectionFilter.cu

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

using namespace cv;

__global__ void sobelFilter(unsigned char *srcImage, unsigned char *dstImage, unsigned int width, unsigned int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float Kx[3][3] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
    float Ky[3][3] = { 1, 2, 1, 0, 0, 0, -1, -2, -1 };

    // only threads inside image will write results
    if ((x >= 3 / 2) && (x < (width - 3 / 2)) && (y >= 3 / 2) && (y < (height - 3 / 2))) {

        // Gradient in x-direction
        float Gx = 0;

        // Loop inside the filter to average pixel values
        for (int ky = -3 / 2; ky <= 3 / 2; ky++) {
            for (int kx = -3 / 2; kx <= 3 / 2; kx++) {

                float fl = srcImage[((y + ky) * width + (x + kx))];
                Gx += fl * Kx[ky + 3 / 2][kx + 3 / 2];
            }
        }

        float Gx_abs = Gx < 0 ? -Gx : Gx;

        // Gradient in y-direction
        float Gy = 0;

        // Loop inside the filter to average pixel values
        for (int ky = -3 / 2; ky <= 3 / 2; ky++) {
            for (int kx = -3 / 2; kx <= 3 / 2; kx++) {

                float fl = srcImage[((y + ky) * width + (x + kx))];
                Gy += fl * Ky[ky + 3 / 2][kx + 3 / 2];
            }
        }

        float Gy_abs = Gy < 0 ? -Gy : Gy;

        float result = Gx_abs + Gy_abs;

        if (result > 255)
            result = 255;

        dstImage[(y * width + x)] = (unsigned char)result;
    }
    else {
        dstImage[y * width + x] = 0;
    }
}

void checkCudaErrors(cudaError_t r) {
    if (r != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(r));
        exit(EXIT_FAILURE);
    }
}

int main() {

    // Read input image
    Mat image = imread("/content/luffy.jpg", IMREAD_COLOR);

    if (image.empty()) {
        printf("Error: Image not found.\n");
        return -1;
    }

    // Convert image to grayscale
    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);

    int width = gray.cols;
    int height = gray.rows;

    size_t imageSize = width * height * sizeof(unsigned char);

    // Allocate host memory for output image
    unsigned char *h_outputImage = (unsigned char *)malloc(imageSize);

    if (h_outputImage == nullptr) {
        fprintf(stderr, "Failed to allocate host memory\n");
        return -1;
    }

    // Allocate device memory
    unsigned char *d_inputImage, *d_outputImage;

    checkCudaErrors(cudaMalloc((void**)&d_inputImage, imageSize));
    checkCudaErrors(cudaMalloc((void**)&d_outputImage, imageSize));

    checkCudaErrors(cudaMemcpy(d_inputImage, gray.data, imageSize, cudaMemcpyHostToDevice));

    // Define CUDA events for timing
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize(ceil(width / 16.0), ceil(height / 16.0));

    cudaEventRecord(start);

    sobelFilter<<<gridSize, blockSize>>>(d_inputImage, d_outputImage, width, height);

    checkCudaErrors(cudaGetLastError());

    cudaEventRecord(stop);

    // Synchronize events
    cudaEventSynchronize(stop);

    // Calculate elapsed time
    float milliseconds = 0;

    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy result back to host
    checkCudaErrors(cudaMemcpy(h_outputImage, d_outputImage, imageSize, cudaMemcpyDeviceToHost));

    // Write output image
    Mat outputImage(height, width, CV_8UC1, h_outputImage);

    imwrite("output_sobel.jpeg", outputImage);

    // Free memory
    free(h_outputImage);

    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Print elapsed time
    printf("Total time taken: %f milliseconds\n", milliseconds);

    return 0;
}

```
```
!apt-get update
!apt-get install -y libopencv-dev pkg-config
```
```
!nvcc -o sobelEdgeDetectionFilter sobelEdgeDetectionFilter.cu `pkg-config --cflags --libs opencv4`
!./sobelEdgeDetectionFilter
```
```
import cv2
from matplotlib import pyplot as plt

# Read and display the output image
output_image_path = '/content/output_sobel.jpeg'
output_image = cv2.imread(output_image_path, cv2.IMREAD_GRAYSCALE)  # Use IMREAD_GRAYSCALE if it's a single-channel image

# Display the image
plt.imshow(output_image, cmap='gray')
plt.title('Edge Detection Output')
plt.axis('off')  # Hide the axes
plt.show()
```

## OUTPUT:

<img width="228" height="411" alt="image" src="https://github.com/user-attachments/assets/a5dfeed7-d5e6-49b5-8561-a090c50d8487" />


## RESULT:
**RESULT:**
Thus, the program has been executed using CUDA to implement the Sobel edge detection filter on the GPU. The input image was converted into grayscale, and its edges were detected using parallel processing. The resulting edge-detected image was obtained and displayed.

Questions:

1. What challenges did you face while implementing the Sobel filter for color images?**

The main challenges were converting color images into grayscale, managing GPU memory and handling boundary pixels to avoid out-of-bounds memory access.

2. How did changing the block size influence the performance of your CUDA implementation?**

Block size affects GPU thread utilization and execution time. An appropriate block size, such as 16×16, can provide efficient parallel processing. However, the optimal block size depends on the GPU and image dimensions.

3. What were the differences in output between the CUDA and CPU implementations? Discuss any discrepancies.**

Both implementations are expected to produce similar edge-detected images. Minor differences may occur due to rounding, gradient calculations and boundary handling. GPU processing can be faster for larger images.

4. Suggest potential optimizations for improving the performance of the Sobel filter.**

- Use shared memory to reduce global memory access.
- Optimize thread block and grid sizes.
- Use constant memory for Sobel kernels.
- Minimize CPU-to-GPU data transfers.
- Ensure efficient memory access patterns.


Deliverables:

Modified CUDA code with comments explaining your changes.
A report summarizing your findings, including graphs of execution times and a comparison of outputs.
Answers to the questions posed in the experiment.
Tools Required:

