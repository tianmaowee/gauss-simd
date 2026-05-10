#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#define MAX_N 1024

// 高斯消元 double + SSE + 部分主元
void gauss_sse(double A[][MAX_N], double b[], double x[], int n) {
    for (int k = 0; k < n; k++) {
        // 部分主元选择
        int max_row = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(A[i][k]) > fabs(A[max_row][k]))
                max_row = i;

        if (max_row != k) {
            // 交换行
            for (int j = 0; j < n; j++) {
                double tmp = A[k][j];
                A[k][j] = A[max_row][j];
                A[max_row][j] = tmp;
            }
            double tmp_b = b[k];
            b[k] = b[max_row];
            b[max_row] = tmp_b;
        }

        double pivot = A[k][k];
        if(fabs(pivot) < 1e-12){
            printf("主元太小，可能奇异矩阵！\n");
            exit(1);
        }

        // 归一化主元行 SSE 向量化（double 用 __m128d，每次处理 2 个 double）
        int j;
        for (j = k + 1; j + 1 < n; j += 2) {
            __m128d v_a = _mm_loadu_pd(&A[k][j]);
            __m128d v_pivot = _mm_set1_pd(pivot);
            v_a = _mm_div_pd(v_a, v_pivot);
            _mm_storeu_pd(&A[k][j], v_a);
        }
        for (; j < n; j++)
            A[k][j] /= pivot;
        b[k] /= pivot;
        A[k][k] = 1.0;

        // 消元下面的行
        for (int i = k + 1; i < n; i++) {
            double factor = A[i][k];
            __m128d v_factor = _mm_set1_pd(factor);

            for (j = k + 1; j + 1 < n; j += 2) {
                __m128d v_ak = _mm_loadu_pd(&A[k][j]);
                __m128d v_ai = _mm_loadu_pd(&A[i][j]);
                v_ai = _mm_sub_pd(v_ai, _mm_mul_pd(v_ak, v_factor));
                _mm_storeu_pd(&A[i][j], v_ai);
            }
            for (; j < n; j++)
                A[i][j] -= factor * A[k][j];

            b[i] -= factor * b[k];
            A[i][k] = 0.0;
        }
    }

    // 回代
    x[n-1] = b[n-1];
    for (int i = n-2; i >= 0; i--) {
        double sum = b[i];
        for (int j = i + 1; j < n; j++)
            sum -= A[i][j] * x[j];
        x[i] = sum;
    }
}

// 初始化矩阵 double
void init_matrix(double A[][MAX_N], double b[], int n) {
    for (int i = 0; i < n; i++) {
        b[i] = 0.0;
        for (int j = 0; j < n; j++) {
            A[i][j] = (rand() % 10) + 1.0;
            b[i] += A[i][j];
        }
    }
}

int main() {
    int n = 1024;
    static double A[MAX_N][MAX_N];
    static double b[MAX_N];
    static double x[MAX_N];

    srand(time(0));
    init_matrix(A, b, n);

    gauss_sse(A, b, x, n);

    // 检查正确性
    double err = 0.0;
    for (int i = 0; i < n; i++)
        err = fmax(err, fabs(x[i] - 1.0));

    printf("算法运行完成\n");
    printf("最大误差 = %.12f\n", err);
    if (err < 1e-7)
        printf("结果：正确 \n");
    else
        printf("结果：错误 \n");

    return 0;
}
