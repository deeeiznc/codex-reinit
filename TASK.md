# Lab: Gradient Descent for Image Denoising

The goal of this lab is to implement a gradient descent in order to perform image denoising. We will mostly rely on the Python library Numpy that implements linear algebra. Its documentation can be found at the following link: https://numpy.org/doc/stable/.

## Preliminary: Discrete differential operators

Let **x** be a vector in $\mathbb{R}^{M \times N}$ which can represent an $M \times N$ image. The discrete difference $\mathbf{Gx}$ of **x** is a finite sequence of tuples defined as

$$(\forall(m, n) \in [\![1, M]\!] \times [\![1, N]\!]) \quad (\mathbf{Gx})_{m,n} = \begin{pmatrix} x_{m,n} - x_{m-1,n} \\ x_{m,n} - x_{m,n-1} \end{pmatrix}. \tag{1}$$

If **x** represents the values of a function $f : \mathbb{R} \to \mathbb{R}^2$ at different samples, $\mathbf{Gx}$ can be interpreted as the discretization of its gradient. Note that, since **x** is 2-dimensional, $(\mathbf{Gx})_{m,n}$ has two dimensions: one for the finite difference along the rows and one for the finite difference along the columns of **x**.

For the sake of simplicity, we will use periodic boundary conditions, i.e. $x_{0,n} = x_{M,n}$ and $x_{m,0} = x_{m,N}$.

## Problem setting

Let $\bar{\mathbf{x}}$ and **y** be two vectors of $\mathbb{R}^{M \times N}$: $\bar{\mathbf{x}}$ represents the initial image while **y** represents the noisy image. Assuming the noise is additive, we can model our problem as

$$\mathbf{y} = \bar{\mathbf{x}} + \mathbf{w},$$

where **w** is the noise vector whose elements are drawn independently from a Gaussian distribution. Our goal is to find $\bar{\mathbf{x}}$ after observing **y**. This is an example of an inverse problem: we know the output of the model and we want to estimate its input.

In order to denoise **y**, we can solve the following optimization problem

$$\hat{\mathbf{x}} \in \arg\min_{\mathbf{x} \in \mathbb{R}^{M \times N}} \mathcal{J}(\mathbf{x}) \stackrel{\text{def}}{=} \frac{1}{2} \|\mathbf{x} - \mathbf{y}\|_2^2 + \lambda \mathcal{R}(\mathbf{x}), \tag{2}$$

where $\lambda$ is a strictly positive parameter that balances the significance of the two terms in the sum and $\mathcal{R}$ is a regularization term called a smooth total variation. It is defined as

$$\mathcal{R}(\mathbf{x}) = \|\mathbf{Gx}\|_\epsilon \stackrel{\text{def}}{=} \sum_{m=1}^{M} \sum_{n=1}^{N} \sqrt{\epsilon + \left\|(\mathbf{Gx})_{m,n}\right\|_2^2},$$

where the parameter $\epsilon$ is a small positive real value which is used to make $\mathcal{R}$ a differentiable function (typically, it can be set to 1e−6). Indeed, the square root is not differentiable at 0.

Problem (2) is a smooth and discrete version of the ROF model proposed in 1992 by Rudin, Osher, and Fatemi for denoising [1].

The goal of $\mathcal{R}$ is to prevent solution of (2) which huge variations: if there is many such variations, the norm of the corresponding $(\mathbf{Gx})_{m,n}$ will be high and the point will not be a minimizer. As a consequence, the term $\mathcal{R}$ smoothens the image in the sense it limits the high variations. The gradient of $\mathcal{R}$ is given by

$$(\forall(m, n) \in [\![1, M]\!] \times [\![1, N]\!]) \quad (\nabla \mathcal{R}(\mathbf{x}))_{m,n} = z^1_{m+1,n} - z^1_{m,n} + z^2_{m,n+1} - z^2_{m,n}, \tag{3}$$

where

$$(\forall(m, n) \in [\![1, M]\!] \times [\![1, N]\!]) \quad z_{m,n} = \frac{-(\mathbf{Gx})_{m,n}}{\sqrt{\epsilon + \|(\mathbf{Gx})_{m,n}\|_2^2}},$$

and the upper index indexes the element in the tuple $z_{m,n}$.

> **Remark 1.** *The cost function in Problem (2) is composed of two terms. The first term, $\frac{1}{2}\|\mathbf{x} - \mathbf{y}\|_2^2$, referred to as the data fitting term, forces a solution $\hat{\mathbf{x}}$ to be close to **y** in term of Euclidean distance. If the noise is not too important, the observed image **y** should not be too different from the true image $\bar{\mathbf{x}}$. However, minimizing this term alone yields the solution $\hat{\mathbf{x}} = \mathbf{y}$, i.e. we have not performed any denoising.*
>
> *Therefore, we need to add a regularization that actually denoises the image. The total variation is often used for this purpose. It is defined as the sum of the variation of a function. Since the gradient measures this variation, the total variation consists in summing all the gradients of f, i.e. $\int \|\nabla f(x)\| \, dx$. The regularization $\mathcal{R}$ used in (2) is a discretization of the total variation. Nonetheless, minimizing the total variation alone yields a constant image, which is not desirable.*
>
> *As a conclusion, we need to minimize a balance between the data fitting term and the total variation regularization. This balance is measured by $\lambda$: if $\lambda$ is too small, the data fitting term is predominant and the final image will not be denoised. On the other hand, if $\lambda$ is too high, the total variation is predominant and the image will be oversmoothed, all the details being lost.*

## Theoretical studies

1. Prove that Problem (2) is convex.

2. Prove that Problem (2) has a solution. Is it unique?

3. (Optional) Derive the formula given in (3).

4. Express the gradient of $\mathcal{J}$. Derive a Lipschitz upper bound for $\nabla \mathcal{J}$.

## Denoising with gradient descent

1. Download the image `lena.png` from Ametice. It will be our original signal $\bar{\mathbf{x}}$.

2. Load the image into Python using your favourite image library. For instance, the code below shows two examples using OpenCV and Scikit-learn libraries

```python
# Loading an image using OpenCV
import cv2
in_img = cv2.imread('lena.jpg', cv2.IMREAD_GRAYSCALE)
# Loading an image using Scikit-learn
import skimage as ski
in_img = ski.io.imread('lena.jpg')

# Since we are doing continuous optimization, do not forget to cast
# the pixel values as floats
in_img = in_img.astype(np.float32)
```

3. Implement a function `rescale()` that rescales a grey-level image with pixel values between 0 and 255 into a grey-level image with normalized pixel values between 0 and 1. In the following questions, we will work on the rescaled image.

4. Implement a function `grad2D()` that implements the discrete difference operator defined in Equation (1).

5. Apply your function `grad2D()` to the image $\bar{\mathbf{x}}$ and display the two images corresponding to each element of the tuple $\mathbf{Gx}$. Display also the Euclidean norm of $\mathbf{Gx}$ as an image. What do you observe?

6. Generate a Gaussian noise with zero-mean and a standard deviation $\sigma = 0.1$. Add this noise to $\bar{\mathbf{x}}$ to build the observed signal **y**. Display the images $\bar{\mathbf{x}}$ and **y**.

7. Apply `grad2D()` to the noisy image **y** and display the Euclidean norm of $\mathbf{Gy}$ as an image. What do you observe? What is the effect of the noise?

8. Write a function `gradient_descent()` that implements the gradient descent to solve Problem (2) and takes as inputs an initial point $\mathbf{x}_0$, **y**, the value of $\lambda$, and $\epsilon$. In particular, explain
   - (a) your strategy to choose a suitable stepsize,
   - (b) your choice for the halting condition,
   - (c) your choice of initial point.

   For this question, we can choose a value for $\lambda$ around 0.05.

9. Denoise **y** using your gradient descent function. Plot the value of the objective function $\mathcal{J}$ through the iterations. What do you observe?

10. Compute the mean square error $\mathcal{E}(\hat{\mathbf{x}}, \bar{\mathbf{x}})$ between the image estimated by your function $\hat{\mathbf{x}}$ and the original image $\bar{\mathbf{x}}$. Then, compute the mean square error $\mathcal{E}(\mathbf{y}, \bar{\mathbf{x}})$ and compare it to $\mathcal{E}(\hat{\mathbf{x}}, \bar{\mathbf{x}})$. What can you conclude?

11. Plot the mean square error $\mathcal{E}(\hat{\mathbf{x}}, \bar{\mathbf{x}})$ with respect to the parameter $\lambda$. What do you observe?

12. (Bonus) Compare your function `gradient_descent()` with the function `minimize()` of the library Scipy. Do the two function return the same results? Do you observe a difference in term of computation time? (You can use the function `perf_counter()` of the standard library `time` to measure the computation time.)

## References

[1] L. I. Rudin, S. Osher, and E. Fatemi. Nonlinear total variation based noise removal algorithms. *Phys. D: Nonlinear Phenom.*, 60(1–4):259–268, Nov. 1992.
