#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define MAX_N 1024

// 高斯消元 + 部分主元
void gauss_serial(double A[][MAX_N], double b[], double x[], int n) {
    for (int k = 0; k < n; k++) {
        // 找当前列最大主元
        int max_row = k;
        for (int i = k + 1; i < n; i++)
            if (fabs(A[i][k]) > fabs(A[max_row][k]))
                max_row = i;

        // 交换行
        if (max_row != k) {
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
        if (fabs(pivot) < 1e-12) {  // 避免除零
            printf("主元太小，可能奇异矩阵！\n");
            exit(1);
        }

        // 归一化主元行
        for (int j = k + 1; j < n; j++)
            A[k][j] /= pivot;
        b[k] /= pivot;
        A[k][k] = 1.0;

        // 消去下面的列
        for (int i = k + 1; i < n; i++) {
            double factor = A[i][k];
            for (int j = k + 1; j < n; j++)
                A[i][j] -= factor * A[k][j];
            b[i] -= factor * b[k];
            A[i][k] = 0.0;
        }
    }

    // 回代
    for (int i = n - 1; i >= 0; i--) {
        x[i] = b[i];
        for (int j = i + 1; j < n; j++)
            x[i] -= A[i][j] * x[j];
    }
}

// 初始化：A随机，b=A*1，真实解x=[1,1,...1]
void init_matrix(double A[][MAX_N], double b[], int n) {
    for (int i = 0; i < n; i++) {
        b[i] = 0.0;
        for (int j = 0; j < n; j++) {
            A[i][j] = (rand() % 10) + 1.0; // 1~10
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
    gauss_serial(A, b, x, n);

    // 正确性检查
    double max_err = 0.0;
    for (int i = 0; i < n; i++) {
        double err = fabs(x[i] - 1.0);
        if (err > max_err) max_err = err;
    }

    printf("算法运行完成\n");
    printf("最大误差 = %.12f\n", max_err);
    if (max_err < 1e-7)
        printf("结果：正确 \n");
    else
        printf("结果：错误 \n");

    return 0;
}
