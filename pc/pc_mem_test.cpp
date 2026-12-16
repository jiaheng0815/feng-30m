/* 引擎侧记忆 tool 单测：学习/追问/身份/更新/提问不误存。
 * 编译： gcc -O2 -o pc/pc_mem_test.exe pc/pc_mem_test.c ../main/feng_memory.c -I../main
 */
#include <stdio.h>
#include <string.h>

#include "feng_memory.h"

static int fails;

static void answer_is(const char *q, const char *want)
{
    char got[128];
    const int hit = feng_mem_answer(q, got, sizeof(got));
    const int ok = want ? (hit == 1 && strcmp(got, want) == 0) : (hit == 0);
    if (!ok) fails++;
    printf("[%s] %-26s -> %s%s%s\n", ok ? "PASS" : "FAIL", q,
           hit ? got : "(交给模型)",
           want && !ok ? "   期望: " : "", want && !ok ? want : "");
}

static void learn_is(const char *s, int want)
{
    const int got = feng_mem_learn(s);
    const int ok = (got == want);
    if (!ok) fails++;
    printf("[%s] learn %-22s -> %d（期望 %d）\n", ok ? "PASS" : "FAIL", s, got, want);
}

int main(void)
{
    feng_mem_clear();

    /* “我是X”不等于报名字：老师/程序员等身份不能被记成名字 */
    learn_is("我是老师", 0);
    answer_is("我叫什么名字？", NULL);
    learn_is("我是阿强", 1);
    answer_is("我叫什么名字？", "你叫阿强。");
    feng_mem_clear();

    /* 记忆套件的 12 个原始用例（说事实 → 追问） */
    learn_is("我叫小雨，请记住。", 1);
    answer_is("我叫什么名字？", "你叫小雨。");
    learn_is("我最喜欢的颜色是黄色。", 1);
    answer_is("我最喜欢什么颜色？", "你最喜欢黄色。");
    learn_is("我住在武汉。", 1);
    answer_is("我住在哪里？", "你住在武汉。");
    learn_is("我养了一只兔子。", 1);
    answer_is("我养了什么？", "你养了兔子。");
    learn_is("我最喜欢蛋糕。", 1);
    answer_is("我最喜欢什么？", "你最喜欢蛋糕。");
    learn_is("我最喜欢的运动是羽毛球。", 1);
    answer_is("我最喜欢什么运动？", "你最喜欢羽毛球。");

    /* 更新类说法：取最新 */
    learn_is("我现在最喜欢的颜色改成蓝色了。", 1);
    answer_is("我最喜欢什么颜色？", "你最喜欢蓝色。");
    learn_is("我搬到成都了。", 1);
    answer_is("我住在哪里？", "你住在成都。");
    learn_is("我现在养的是乌龟。", 1);
    answer_is("我养了什么？", "你养了乌龟。");

    /* 身份：确定性口径（这正是板端"串名字"残余的最终保证） */
    answer_is("你叫什么名字？", "我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI。");
    answer_is("你是谁？", "我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI。");
    answer_is("谁训练了你？", "我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI。");
    answer_is("你是谁开发的？", "我是 feng，一个由个人开发者 jiaheng 独立开发训练的 AI。");

    /* 提问不能被当成陈述存进去 */
    feng_mem_clear();
    learn_is("我叫什么名字？", 0);
    answer_is("我叫什么名字？", NULL);                 /* 没存过 -> 交回模型 */
    learn_is("我最喜欢的颜色是什么？", 0);
    answer_is("我最喜欢什么颜色？", NULL);

    /* 没学过的类目 -> 交回模型 */
    feng_mem_clear();
    answer_is("我最喜欢什么运动？", NULL);
    answer_is("我住在哪里？", NULL);
    answer_is("今天天气怎么样？", NULL);

    /* "我是X" 只在像名字时才记 */
    learn_is("我是一个学生。", 0);
    learn_is("我是阿强。", 1);
    answer_is("我叫什么名字？", "你叫阿强。");

    /* 通用键值槽（v3.17 扩展）：任意短键都能记/问 */
    feng_mem_clear();
    learn_is("我最喜欢的书是《小王子》。", 1);
    answer_is("我最喜欢什么书？", "你最喜欢《小王子》。");
    answer_is("我最喜欢的书是什么？", "你最喜欢《小王子》。");
    learn_is("我的生日是3月5日。", 1);
    answer_is("我的生日是什么？", "你的生日是3月5日。");
    answer_is("我的生日是几号？", "你的生日是3月5日。");
    learn_is("我的家乡是武汉。", 1);
    answer_is("我的家乡是哪里？", "你的家乡是武汉。");
    learn_is("我的职业是程序员。", 1);
    answer_is("我的职业是什么？", "你的职业是程序员。");
    /* 更新与覆盖 */
    learn_is("我最喜欢的书是《活着》。", 1);
    answer_is("我最喜欢什么书？", "你最喜欢《活着》。");
    /* 问助手自己的偏好 -> 不该拿用户记忆回答 */
    answer_is("你最喜欢什么颜色？", NULL);
    /* 没记过的键 -> 交回模型 */
    answer_is("我最喜欢什么电影？", NULL);
    /* 少一个"最"的追问也要命中同一个键（回归：曾经落到无名槽答错） */
    learn_is("我最喜欢的颜色是蓝色。", 1);
    answer_is("我喜欢什么颜色？", "你最喜欢蓝色。");
    /* 专用槽的其它问法 */
    learn_is("我的宠物是猫。", 1);
    answer_is("我的宠物是什么？", "你养了猫。");
    learn_is("我叫小雨。", 1);
    answer_is("我的名字是什么？", "你叫小雨。");
    learn_is("我住在杭州。", 1);
    answer_is("我住在哪个城市？", "你住在杭州。");

    /* 列出已记事实（v3.17 扩展） */
    feng_mem_clear();
    answer_is("你还记得什么？", "我还没有记住你的信息。");
    learn_is("我叫小雨，请记住。", 1);
    learn_is("我最喜欢的颜色是蓝色。", 1);
    learn_is("我养了一只乌龟。", 1);
    answer_is("你还记得什么？", "我记得：你叫小雨；你养了乌龟；你的颜色是蓝色。");
    /* 遗忘单项与全部 */
    answer_is("忘掉我的颜色", "好，我忘掉了你的颜色。");
    answer_is("我最喜欢什么颜色？", "我不记得你的颜色了。");
    answer_is("忘掉我的生日", "我没有记过你的生日。");
    learn_is("我的生日是3月5日。", 1);
    answer_is("别记我的生日了", "好，我忘掉了你的生日。");
    answer_is("我的生日是什么？", "我不记得你的生日了。");    /* 墓碑：不再让模型凭上下文答出来 */
    learn_is("我的生日是6月1日。", 1);                       /* 重新学习解除墓碑 */
    answer_is("我的生日是什么？", "你的生日是6月1日。");
    answer_is("把记住的都忘掉", "好，我把记住的这些都忘掉了。");
    answer_is("你还记得什么？", "我还没有记住你的信息。");

    /* 持久化：导出/导入（NVS/文件共用格式） */
    feng_mem_clear();
    char store[1024];
    if (feng_mem_export(store, sizeof(store)) != 0) { fails++; puts("[FAIL] 空记忆导出应为 0"); }
    learn_is("我叫小雨。", 1);
    learn_is("我最喜欢的颜色是蓝色。", 1);
    learn_is("我养了一只乌龟。", 1);
    answer_is("忘掉我的生日", "我没有记过你的生日。");
    const int elen = feng_mem_export(store, sizeof(store));
    if (elen <= 0) { fails++; puts("[FAIL] 导出失败"); }
    feng_mem_clear();
    if (!feng_mem_import(store)) { fails++; puts("[FAIL] 导入失败"); }
    answer_is("我叫什么名字？", "你叫小雨。");
    answer_is("我最喜欢什么颜色？", "你最喜欢蓝色。");
    answer_is("我养了什么？", "你养了乌龟。");

    feng_mem_clear();
    if (!feng_mem_import("name\t小雷\r")) { fails++; puts("[FAIL] 无换行的 CRLF 导入失败"); }
    answer_is("我叫什么名字？", "你叫小雷。");
    if (feng_mem_import("name\t小雷\nbogus\tx\n")) { fails++; puts("[FAIL] 未知记录应拒绝"); }
    answer_is("我叫什么名字？", "你叫小雷。");
    if (feng_mem_import("name\t\xE4")) { fails++; puts("[FAIL] 截断 UTF-8 应拒绝"); }
    answer_is("我叫什么名字？", "你叫小雷。");
    char too_long[300];
    memset(too_long, 'x', sizeof(too_long));
    memcpy(too_long, "name\t", 5);
    too_long[sizeof(too_long) - 1] = 0;
    if (feng_mem_import(too_long)) { fails++; puts("[FAIL] 超长记录应拒绝"); }
    answer_is("我叫什么名字？", "你叫小雷。");

    /* A-01 回归：键+值合计 >= KEY_CAP 但各自合法的长槽位（电话号码、长日期）
     * 不得被误拒；all-or-nothing 下也不得连带拒掉同一次导入里的其他合法行。
     * 旧校验用 strlen(t1+1) 量「键+tab+值」整段，24 字节的合法行被判非法。 */
    feng_mem_clear();
    learn_is("我的电话号码是13812345678", 1);
    const int elen_long = feng_mem_export(store, sizeof(store));
    if (elen_long <= 0) { fails++; puts("[FAIL] 长槽位导出失败"); }
    feng_mem_clear();
    if (!feng_mem_import(store)) { fails++; puts("[FAIL] 长槽位导入失败（A-01）"); }
    answer_is("我的电话号码是什么？", "你的电话号码是13812345678。");

    feng_mem_clear();
    if (!feng_mem_import("name\t小明\nslot\t生日\t1995年12月31日\n")) {
        fails++; puts("[FAIL] name+长生日槽混合导入失败（A-01 放大）");
    }
    answer_is("我叫什么名字？", "你叫小明。");
    answer_is("我的生日是什么？", "你的生日是1995年12月31日。");

    /* A-02 回归：值里的控制字符在导出时清洗成空格，export→import 不断链。
     * （串口粘贴含控制字节的文本即可触发；旧导出只清洗 \t\n\r。） */
    feng_mem_clear();
    learn_is("我叫A\x01B", 1);
    const int elen_ctl = feng_mem_export(store, sizeof(store));
    if (elen_ctl <= 0) { fails++; puts("[FAIL] 控制字符导出失败"); }
    feng_mem_clear();
    if (!feng_mem_import(store)) { fails++; puts("[FAIL] 控制字符导入失败（A-02）"); }

    printf("\n%s（%d 个失败）\n", fails ? "有失败" : "全部通过", fails);
    return fails ? 1 : 0;
}
