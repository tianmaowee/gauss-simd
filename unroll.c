#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>

#define MAX_N 1024

void gauss_sse_unroll(double A[][MAX_N], double b[], double x[], int n) {
    for (int k = 0; k < n; k++) {
        double pivot = A[k][k];
        __m128d v_pivot = _mm_set1_pd(pivot);

        int j;
        // 循环展开 4 个 double（2 个 SSE 向量）
        for (j = k + 1; j + 3 < n; j += 4) {
            __m128d a1 = _mm_loadu_pd(&A[k][j]);
            __m128d a2 = _mm_loadu_pd(&A[k][j+2]);
            a1 = _mm_div_pd(a1, v_pivot);
            a2 = _mm_div_pd(a2, v_pivot);
            _mm_storeu_pd(&A[k][j], a1);
            _mm_storeu_pd(&A[k][j+2], a2);
        }
        for (; j < n; j++) A[k][j] /= pivot;

        b[k] /= pivot;
        A[k][k] = 1.0;

        for (int i = k + 1; i < n; i++) {
            double factor = A[i][k];
            __m128d v_factor = _mm_set1_pd(factor);

            for (j = k + 1; j + 3 < n; j += 4) {
                __m128d ak1 = _mm_loadu_pd(&A[k][j]);
                __m128d ak2 = _mm_loadu_pd(&A[k][j+2]);
                __m128d ai1 = _mm_loadu_pd(&A[i][j]);
                __m128d ai2 = _mm_loadu_pd(&A[i][j+2]);

                ai1 = _mm_sub_pd(ai1, _mm_mul_pd(ak1, v_factor));
                ai2 = _mm_sub_pd(ai2, _mm_mul_pd(ak2, v_factor));

                _mm_storeu_pd(&A[i][j], ai1);
                _mm_storeu_pd(&A[i][j+2], ai2);
            }
            for (; j < n; j++)
                A[i][j] -= factor * A[k][j];

            b[i] -= factor * b[k];
            A[i][k] = 0.0;
        }
    }

    x[n-1] = b[n-1];
    for (int i = n-2; i >= 0; i--) {
        double sum = b[i];
        for (int j = i+1; j < n; j++)
            sum -= A[i][j] * x[j];
        x[i] = sum;
    }
}

void init_matrix(double A[][MAX_N], double b[], int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            A[i][j] = rand() % 10 + 1.0;
        b[i] = 0.0;
        for (int j = 0; j < n; j++)
            b[i] += A[i][j];
    }
}

int main() {
    int n = 1024;
    static double A[MAX_N][MAX_N];
    static double b[MAX_N];
    static double x[MAX_N];

    init_matrix(A, b, n);
    gauss_sse_unroll(A, b, x, n);

    double err = 0.0;
    for(int i=0; i<n; i++)
        if(fabs(x[i]-1.0) > err) err = fabs(x[i]-1.0);

    printf("算法运行完成\n");
    printf("最大误差 = %.12f\n", err);
    if(err < 1e-7)
        printf("结果：正确 \n");
    else
        printf("结果：错误 \n");

    return 0;
}
