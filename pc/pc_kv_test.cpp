/* KV 量化对比测试（PC）：喂一段**长 prompt**，再用同一套贪心解码生成 N 个 token。
 *
 * 同一份源码分别在三种 KV 模式下编译（fp32 / FENG_KV_INT8=1 / FENG_KV_Q2=1），
 * 输出应当一致或高度接近 —— 这是"改 KV 量化后没有把模型搞坏"的回归依据。
 *
 * 用法：pc_kv_test <model_export 目录> <prompt.txt> [max_new] [prompt_chars]
 *       prompt_chars > 0 时只取 prompt 的前 N 个字符（用来扫描"上下文长度 vs 质量"）
 * 输出：模式、KV 字节数、prompt token 数、生成文本
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>

#include "feng.h"
#include "feng_tokenizer.h"

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "oom %zu\n", n); exit(1); }
    memset(p, 0, n);
    return p;
}

static unsigned char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "无法打开文件：%s\n", path); exit(1); }
    unsigned char *buf = NULL;
    long n = -1;
    size_t size = 0;
    const char *error = NULL;
    if (fseek(f, 0, SEEK_END) != 0) { error = "fseek(SEEK_END) 失败"; goto fail; }
    n = ftell(f);
    if (n < 0 || (uintmax_t)n > (uintmax_t)SIZE_MAX - 1u) {
        error = "文件长度无效或超出可分配范围";
        goto fail;
    }
    size = (size_t)n;
    if (fseek(f, 0, SEEK_SET) != 0) { error = "fseek(SEEK_SET) 失败"; goto fail; }
    buf = (unsigned char *)malloc(size + 1);
    if (!buf) { error = "文件缓冲分配失败"; goto fail; }
    if (fread(buf, 1, size, f) != size) { error = "文件读取不完整"; goto fail; }
    buf[size] = 0;
    if (fclose(f) != 0) { f = NULL; error = "fclose 失败"; goto fail; }
    f = NULL;
    *len = size;
    return buf;
fail:
    fprintf(stderr, "%s：%s\n", error, path);
    free(buf);
    if (f && fclose(f) != 0) fprintf(stderr, "关闭文件失败：%s\n", path);
    exit(1);
}

#if FENG_KV_Q2
#define KV_MODE "q2"
#elif FENG_KV_INT8
#define KV_MODE "int8"
#elif FENG_KV_FP16
#define KV_MODE "fp16"
#else
#define KV_MODE "fp32"
#endif

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : ".";
    const char *prompt_file = argc > 2 ? argv[2] : "pc/prompt_long.txt";
    const int ctx = 2048;
    int max_new = 64;
    if (argc > 3) {
        const char *arg = argv[3];
        char *end = NULL;
        errno = 0;
        const long value = strtol(arg, &end, 10);
        if (*arg < '0' || *arg > '9' || errno != 0 || end == arg || *end != '\0' ||
            value < 0 || value > ctx) {
            fprintf(stderr, "max_new 必须是 0..%d 的十进制整数\n", ctx);
            return 1;
        }
        max_new = (int)value;
    }
    const int prompt_chars = argc > 4 ? atoi(argv[4]) : 0;
    char path[512];
    size_t mlen = 0, tlen = 0, plen = 0;

    snprintf(path, sizeof(path), "%s/model.bin", dir);
    unsigned char *mblob = read_file(path, &mlen);
    snprintf(path, sizeof(path), "%s/tokenizer.bin", dir);
    unsigned char *tblob = read_file(path, &tlen);
    unsigned char *ptext = read_file(prompt_file, &plen);
    if (prompt_chars > 0 && (size_t)prompt_chars < plen) {
        ptext[prompt_chars] = 0;          /* 截断到指定字符数（UTF-8 边界对齐由调用者保证） */
        plen = (size_t)prompt_chars;
    }

    feng_model_t m;
    if (feng_model_init(&m, mblob, mlen) != 0) {
        fprintf(stderr, "model init failed\n"); return 1;
    }
    feng_tok_t tok;
    if (feng_tok_load(&tok, tblob, tlen) != 0) { fprintf(stderr, "tokenizer load failed\n"); return 1; }

    if (plen > SIZE_MAX - 256u || plen + 64u > SIZE_MAX / sizeof(int) ||
        plen > (size_t)INT_MAX - 64u) {
        fprintf(stderr, "prompt 文件过大，无法安全分词：%zu bytes\n", plen);
        return 1;
    }
    const size_t text_cap = plen + 256u;
    const size_t id_cap = plen + 64u;
    char *text = (char *)xmalloc(text_cap);
    snprintf(text, text_cap, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
             (const char *)ptext);
    int *ids = (int *)xmalloc(sizeof(int) * id_cap);
    const int n = feng_tok_encode(&tok, text, ids, (int)id_cap);

    feng_kv_t kv;
    memset(&kv, 0, sizeof(kv));
    kv.ctx = ctx; kv.len = 0;
    const size_t kv_bytes = feng_kv_bytes(&m, ctx);      /* 显示用总量（含 scale） */
    const size_t kv_data = feng_kv_data_bytes(&m, ctx);  /* 单个 cache 的数据，不含 scale */
    kv.k_cache = xmalloc(kv_data + 64);
    kv.v_cache = xmalloc(kv_data + 64);
#if FENG_KV_INT8 || FENG_KV_Q2
    const size_t n_sc = feng_kv_scale_slots(&m, ctx);
    kv.k_scale = (uint16_t *)xmalloc(n_sc * 2);
    kv.v_scale = (uint16_t *)xmalloc(n_sc * 2);
#endif

    feng_workspace_t ws;
    const int h = m.hdr.hidden, ff = m.hdr.ffn, v = m.hdr.vocab;
    ws.max_ctx = ctx;
    ws.rope_key_dim = 0;
    ws.rope_key_theta = 0.0f;
    ws.x = (float *)xmalloc(sizeof(float) * h);
    ws.xn = (float *)xmalloc(sizeof(float) * h);
    ws.q = (float *)xmalloc(sizeof(float) * h);
    ws.k = (float *)xmalloc(sizeof(float) * h);
    ws.v = (float *)xmalloc(sizeof(float) * h);
    ws.attn = (float *)xmalloc(sizeof(float) * h);
    ws.proj = (float *)xmalloc(sizeof(float) * h);   /* attn/down 投影都输出 hidden */
    ws.gate = (float *)xmalloc(sizeof(float) * ff);
    ws.up = (float *)xmalloc(sizeof(float) * ff);
    ws.ffn = (float *)xmalloc(sizeof(float) * ff);
    ws.logits = (float *)xmalloc(sizeof(float) * v);
    ws.scratch = (float *)xmalloc(sizeof(float) * (ctx > ff ? ctx : ff));

    if (max_new < 0 || max_new > ctx || n <= 0 || n > ctx || max_new >= ctx - n) {
        fprintf(stderr, "prompt too long: %d tokens (max_new=%d ctx=%d)\n", n, max_new, ctx);
        return 1;
    }
    float *logits = NULL;
    for (int i = 0; i < n; i++) {
        logits = feng_forward(&m, &kv, &ws, ids[i], i);
        if (!logits) {
            fprintf(stderr, "prefill forward 失败：token=%d pos=%d\n", ids[i], i);
            return 1;
        }
    }

    printf("mode=%s  ctx=%d  kv=%.2f MB  prompt_tokens=%d  gen=%d\n",
           KV_MODE, ctx, kv_bytes / 1048576.0, n, max_new);
    printf("OUT: ");
    for (int step = 0; step < max_new; step++) {
        if (!logits) {
            fprintf(stderr, "decode logits 为空，拒绝进入 argmax\n");
            return 1;
        }
        const int t = feng_argmax(logits, v);
        if (t == tok.id_im_end || t == tok.id_eot) break;
        char b[128];
        const int nb = feng_tok_decode_token(&tok, t, b, sizeof(b));
        if (nb < 0 || nb > (int)sizeof(b)) {
            fprintf(stderr, "token 解码失败或缓冲不足：%d\n", t);
            return 1;
        }
        fwrite(b, 1, (size_t)nb, stdout);
        logits = feng_forward(&m, &kv, &ws, t, n + step);
        if (!logits) {
            fprintf(stderr, "decode forward 失败：token=%d pos=%d\n", t, n + step);
            return 1;
        }
    }
    printf("\n");
    return 0;
}
