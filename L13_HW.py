import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def display_image(title, image):
    plt.figure(figsize=(8,8))
    if len(image.shape) == 2:
        plt.imshow(image, cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

def save_image(image, original_path):
    base, ext = os.path.splitext(original_path)
    new_path = base + "_edited" + ext
    cv2.imwrite(new_path, image)
    print(f"IMAGE SAVED AS: {new_path}")

def prewitt_edge(gray):
    kernelx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
    kernely = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
    x = cv2.filter2D(gray, -1, kernelx)
    y = cv2.filter2D(gray, -1, kernely)
    return cv2.bitwise_or(x,y)

def roberts_edge(gray):
    kernelx = np.array([[1,0],[0,-1]])
    kernely = np.array([[0,1],[-1,0]])
    x = cv2.filter2D(gray, -1, kernelx)
    y = cv2.filter2D(gray, -1, kernely)
    return cv2.bitwise_or(x,y)

def interactive_edge_detection(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print("404 ERROR: IMAGE NOT FOUND!")
        return

    original = image.copy()
    history = []

    display_image("Original Image", image)

    while True:

        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        print("\nSelect an option:")
        print("1. Sobel Edge Detection")
        print("2. Canny Edge Detection")
        print("3. Laplacian Edge Detection")
        print("4. Gaussian Smoothing")
        print("5. Median Filtering")
        print("6. Prewitt Edge Detection")
        print("7. Roberts Edge Detection")
        print("8. Scharr Edge Detection")
        print("9. Undo")
        print("10. Reset")
        print("q. Exit")

        choice = input("Enter your choice: ")

        if choice in [str(i) for i in range(1,9)]:
            history.append(image.copy())

        if choice == "1":
            sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
            image = cv2.bitwise_or(sobel_x.astype(np.uint8), sobel_y.astype(np.uint8))
            display_image("Sobel Edge Detection", image)

        elif choice == "2":
            lower = int(input("Enter lower threshold: "))
            upper = int(input("Enter upper threshold: "))
            image = cv2.Canny(gray_image, lower, upper)
            display_image("Canny Edge Detection", image)

        elif choice == "3":
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            image = np.abs(laplacian).astype(np.uint8)
            display_image("Laplacian Edge Detection", image)

        elif choice == "4":
            k = int(input("Kernel size (odd): "))
            image = cv2.GaussianBlur(image, (k,k), 0)
            display_image("Gaussian Blur", image)

        elif choice == "5":
            k = int(input("Kernel size (odd): "))
            image = cv2.medianBlur(image, k)
            display_image("Median Filter", image)

        elif choice == "6":
            image = prewitt_edge(gray_image)
            display_image("Prewitt Edge Detection", image)

        elif choice == "7":
            image = roberts_edge(gray_image)
            display_image("Roberts Edge Detection", image)

        elif choice == "8":
            scharr_x = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
            scharr_y = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
            image = cv2.bitwise_or(scharr_x.astype(np.uint8), scharr_y.astype(np.uint8))
            display_image("Scharr Edge Detection", image)

        elif choice == "9":
            if history:
                image = history.pop()
                display_image("Undo:", image)
            else:
                print("UNABLE TO UNDO, Did you even make any changes?")

        elif choice == "10":
            image = original.copy()
            history.clear()
            display_image("Reset to Original", image)

        elif choice == "q":
            save_image(image, image_path)
            print("EXITING...")
            break

        else:
            print("INVALID CHOICE")

interactive_edge_detection('unknown2.jpg')