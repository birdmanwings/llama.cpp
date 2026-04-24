#include <stdio.h>
#include <string.h>
#include "ggml/include/ggml.h"
#include "ggml/include/ggml-cpu.h"

int main() {
    struct ggml_init_params params = {
        .mem_size   = 16 * 1024 * 1024,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    struct ggml_context * ctx = ggml_init(params);

    // 权重矩阵 W: ne[0]=3, ne[1]=2  => 2行3列
    //  内存: [1, 2, 3, 4, 5, 6]
    //  读取时: 行0=[1,2,3], 行1=[4,5,6]
    struct ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    float w_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    memcpy(W->data, w_data, sizeof(w_data));
    ggml_set_name(W, "W");

    // 输入向量 x: ne[0]=3, ne[1]=1  => 1行3列
    //  内存: [1, 0, 0]
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 1);
    float x_data[] = {1.0f, 0.0f, 0.0f};
    memcpy(x->data, x_data, sizeof(x_data));
    ggml_set_name(x, "x");

    // ggml_mul_mat(W, x) => 结果 = W^T x x
    // W^T shape [2,3], x shape [3,1] => result shape [2,1]
    struct ggml_tensor * result = ggml_mul_mat(ctx, W, x);
    ggml_set_name(result, "result");

    printf("=== ggml_tensor 的 ne 和 nb ===\n");
    printf("W: ne=[%lld, %lld]  nb=[%zu, %zu]\n",
           W->ne[0], W->ne[1], W->nb[0], W->nb[1]);
    printf("  ne[0]=3 (一行有3个元素)\n");
    printf("  ne[1]=2 (共2行)\n");
    printf("  nb[0]=4 (相邻两列差4字节=sizeof(float))\n");
    printf("  nb[1]=12 (相邻两行差12字节=3列x4字节)\n\n");

    printf("x: ne=[%lld, %lld]  nb=[%zu, %zu]\n",
           x->ne[0], x->ne[1], x->nb[0], x->nb[1]);
    printf("result: ne=[%lld, %lld]\n\n", result->ne[0], result->ne[1]);

    printf("=== 计算图执行前: result 的数据是垃圾值 ===\n");
    // 注意：执行前 data 里是未初始化的内存
    printf("执行前 result[0] = %g  (垃圾值)\n\n",
           *(float*)result->data);

    printf("=== 构建计算图 ===\n");
    printf("ggml_build_forward_expand(graph, result)\n");
    printf("这步只是建立执行顺序: x -> W -> result\n\n");

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);

    printf("=== 执行计算图 ===\n");
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    float r0 = ggml_get_f32_1d(result, 0);
    float r1 = ggml_get_f32_1d(result, 1);
    printf("执行后 result[0]=%g, result[1]=%g\n\n", r0, r1);

    printf("=== 验证: ggml_mul_mat(W,x) = W^T * x ===\n");
    printf("W   = [[1,2,3],[4,5,6]]  (2行3列)\n");
    printf("W^T = [[1,4],[2,5],[3,6]] (3行2列)\n");
    printf("x   = [[1],[0],[0]]\n");
    printf("W^T * x = [[1*1+2*0+3*0],[4*1+5*0+6*0]] = [[1],[4]]\n");
    printf("实际结果: [%g, %g] %s\n", r0, r1,
           (r0==1.0f && r1==4.0f) ? "正确!" : "有误");

    ggml_free(ctx);
    return 0;
}
