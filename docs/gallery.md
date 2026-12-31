# 同题诗集

[返回首页](../README.md) · [训练方法](training.md) · [原始输出](../benchmarks/v1/comparison)

每个版本使用相同的 8 组输入。每次生成 12 个候选并按同一规则重排，下表保留程序返回的第一名，未手工改字。相同种子不代表不同模型会选择相同的字。可以先读诗，再看分数。

[江南春雨](#江南春雨) · [春江花月](#春江花月) · [宇治川](#宇治川) · [夜泊](#夜泊) · [山行](#山行) · [秋江晚渡](#秋江晚渡) · [山中听雨](#山中听雨) · [登楼](#登楼)

![各档测试困惑度、CPU 写诗耗时和权重大小](scales.svg)

## 训练与权重

| 模型 | 层 × 维度 | 头数 | 峰值学习率 | 最优轮 / 总轮 | 验证 PPL | 测试 PPL | 去标题 PPL | 训练及评估 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| [tiny · 3M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-tiny-v1.npz) | 4 × 192 | 3 | 0.0012 | 19 / 20 | 94.66 | 95.87 | 103.25 | 4.3 分 |
| [base · 13M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-v1.npz) | 6 × 384 | 6 | 0.0012 | 16 / 20 | 78.74 | 79.68 | 87.30 | 5.6 分 |
| [large · 53.6M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-large-v1.npz) | 10 × 640 | 10 | 0.00072 | 7 / 11 | 80.42 | 81.94 | 88.96 | 5.1 分 |
| [xl · 89.8M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-xl-v1.npz) | 12 × 768 | 12 | 0.0006 | 6 / 10 | 81.03 | 82.49 | 88.58 | 6.9 分 |
| [xxl · 161.6M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-xxl-v1.npz) | 16 × 896 | 14 | 0.000514 | 5 / 9 | 80.52 | 82.19 | 88.99 | 10.3 分 |
| [max · 259.4M](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-max-v1.npz) | 20 × 1024 | 16 | 0.00045 | 5 / 9 | 81.08 | 82.99 | 90.02 | 15.3 分 |

测试集每档均为 4,472 首。图中耗时是同机 CPU 四线程预热后，前四组七言四句任务各一次的中位数，包含采样和重排，不含装载。速度受设备和后台负载影响。橙色表示验证集最优，未用测试集挑选。

共 48 首中有 0 首的编码正文与训练集中的整首诗完全相同。单句、意象和短语仍可能重合。

## 江南春雨

7 言 × 4 句 · 种子 89 · 关键词 烟雨 归舟

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 烟雨江南春草绿，归舟水北暮云横。<br>小舟又得东风起，满眼梨花月正明。 |
| [base](../benchmarks/v1/comparison/base.json) | 江南烟雨已昏黄，系缆归舟思渺茫。<br>杜宇不知何处去，一声清泪落垂杨。 |
| [large](../benchmarks/v1/comparison/large.json) | 烟雨蒙蒙护晓寒，归舟无限落花间。<br>溪山好处留人住，只有春禽唤我闲。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 烟雨萧萧夜气清，归舟未系柳阴行。<br>忽闻杜宇一声过，知是愁人睡不成。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 雨余烟雨又晴时，杨柳归舟送我归。<br>醉里不知何处笛，一声飞入钓鱼扉。 |
| [max](../benchmarks/v1/comparison/max.json) | 烟雨蒙蒙山气昏，归舟重上石门门。<br>江南今日春如许，无限风光属谢鲲。 |

[回到目录](#同题诗集)

## 春江花月

7 言 × 4 句 · 种子 123 · 藏头 春江花月

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 春江万顷漾晴沙，江上花光处士家。<br>花下金盆香不断，月明犹自照天涯。 |
| [base](../benchmarks/v1/comparison/base.json) | 春江流水落花前，江上游人忆去年。<br>花下樽前莫惆怅，月明风急柳绵绵。 |
| [large](../benchmarks/v1/comparison/large.json) | 春风吹落海棠花，江上人间物物华。<br>花底飞来何处去，月明惟有杜鹃家。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 春来无处不闲游，江上花枝奈客愁。<br>花落鸟啼寒食雨，月明人去水空流。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 春风浩荡雨霏霏，江上行人去不归。<br>花影忽来何处落，月明谁为惜芳菲。 |
| [max](../benchmarks/v1/comparison/max.json) | 春光何事最相亲，江上无情最恼人。<br>花落莺啼如有语，月明谁是惜芳晨。 |

[回到目录](#同题诗集)

## 宇治川

7 言 × 4 句 · 种子 42 · 关键词 晚风 流水

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 晚风吹雨破寒光，流水东南送夕阳。<br>我欲洗心归去好，为君一洗簿书香。 |
| [base](../benchmarks/v1/comparison/base.json) | 晚风吹雨出山来，流水声中过钓台。<br>欲问生涯在何处，秋光无限逐云开。 |
| [large](../benchmarks/v1/comparison/large.json) | 晚风吹动碧琅玕，流水淙潺漱玉寒。<br>我欲骑鲸游汗漫，梦魂应在武陵山。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 晚风吹雨入栏干，流水无情亦自宽。<br>欲把一杯酬此景，强将衰鬓插鱼竿。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 晚风吹尽绿杨烟，流水声中又一年。<br>春鸟不来人自老，树头啼血故依然。 |
| [max](../benchmarks/v1/comparison/max.json) | 晚风吹雨送行舟，流水声中不自由。<br>人道江南有佳处，何须更上仲宣楼。 |

[回到目录](#同题诗集)

## 夜泊

7 言 × 4 句 · 种子 123 · 指定嵌词 孤舟 明月

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 孤棹孤舟入杳冥，夜深明月满江城。<br>此时不与人同看，却作今宵一段明。 |
| [base](../benchmarks/v1/comparison/base.json) | 夜泊孤舟一叶轻，碧天明月满江城。<br>渔人不解相思语，正听芦花暗雪声。 |
| [large](../benchmarks/v1/comparison/large.json) | 孤游孤舟夜泊迟，江南明月照东篱。<br>一声吹落芦花外，惊起渔家晓鼓时。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 夜泊孤舟客自惊，寒江明月一钩平。<br>渔翁醉卧蓬窗下，闲倚栏干看月明。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 孤灯孤舟夜欲分，隔江明月不堪闻。<br>江南江北谁为客，三十六峰何处云。 |
| [max](../benchmarks/v1/comparison/max.json) | 独宿孤舟梦亦惊，数声明月照江明。<br>不知身在云边寺，却有钟声两寺名。 |

[回到目录](#同题诗集)

## 山行

5 言 × 4 句 · 种子 42 · 关键词 松风 白云

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 松风吹古木，山日白云飞。<br>老眼看山色，闲行不忍归。 |
| [base](../benchmarks/v1/comparison/base.json) | 松风吹梦醒，山月白云明。<br>此兴谁能会，孤舟夜自行。 |
| [large](../benchmarks/v1/comparison/large.json) | 松风吹不尽，山雨白云晴。<br>一片幽人意，清和啼鸟声。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 松风吹梦醒，山月白云生。<br>不见人间事，此身天地情。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 松风吹雨声，石壁白云生。<br>山翁与樵子，相对话头行。 |
| [max](../benchmarks/v1/comparison/max.json) | 松风吹不散，山月白云清。<br>一片仙家景，分明著姓名。 |

[回到目录](#同题诗集)

## 秋江晚渡

5 言 × 4 句 · 种子 42 · 关键词 孤舟 明月

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 孤舟秋色外，明月水光中。<br>独立寒江上，人家有异同。 |
| [base](../benchmarks/v1/comparison/base.json) | 孤舟泊寒水，明月照秋江。<br>何处吹芦苇，萧萧霜露凉。 |
| [large](../benchmarks/v1/comparison/large.json) | 孤舟何处去，明月满江枫。<br>一夜芦花起，风声万点中。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 孤舟逐夜行，明月满江城。<br>潮落知何处，无人识此情。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 孤舟系柳阴，明月照江心。<br>一片西风起，渔歌烟水深。 |
| [max](../benchmarks/v1/comparison/max.json) | 孤舟泊岸处，明月照江流。<br>夜半一声笛，清风万里秋。 |

[回到目录](#同题诗集)

## 山中听雨

5 言 × 8 句 · 种子 17 · 关键词 竹林 山窗

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 竹林鸣雨声，山窗滴滴声。<br>小雨作寒食，孤灯照客情。<br>夜深闻犬吠，春冷觉蛩鸣。<br>欲识林泉兴，谁能伴此生。 |
| [base](../benchmarks/v1/comparison/base.json) | 竹林深处雨，山窗暗疎钟。<br>客梦听啼鸟，幽情寄远峰。<br>云迷岩下石，风急竹间松。<br>闲坐吟诗久，秋声入夜蛩。 |
| [large](../benchmarks/v1/comparison/large.json) | 竹林久不到，山窗幽兴长。<br>风动水声急，雨来花气凉。<br>云烟生暮色，草木失新芳。<br>远宦仍羁旅，天涯多异乡。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 竹林深处住，山窗高卧时。<br>静中有余乐，一一两三奇。<br>雨洗青苔地，风敲碧玉枝。<br>平生丘壑趣，更觉此心宜。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 竹林清夜雨，山窗耿残灯。<br>风月三五夕，幽人一枕肱。<br>无言对儿女，起坐不成僧。<br>我欲往从之，为君歌此兴。 |
| [max](../benchmarks/v1/comparison/max.json) | 竹林有清音，山窗无俗尘。<br>故人今夜月，明发一秋新。<br>凉风吹户牖，落叶满衣巾。<br>更欲理归梦，为君聊洗君。 |

[回到目录](#同题诗集)

## 登楼

7 言 × 8 句 · 种子 17 · 关键词 落日 长江

| 模型 | 生成结果 |
|:---|:---|
| [tiny](../benchmarks/v1/comparison/tiny.json) | 落日空山万里平，长江如镜鉴中明。<br>青天北望千家阙，碧海东流万古情。<br>画栋半空金翡翠，飞甍长带绣芙蓉。<br>醉眠不觉乘风去，卧看群山月满城。 |
| [base](../benchmarks/v1/comparison/base.json) | 西风落日小楼前，城上长江水拍天。<br>万里客帆冲雪浪，一春归鸟送秋千。<br>高城画角催残角，故国丹山在远烟。<br>莫倚层楼思往事，古今兴废几人全。 |
| [large](../benchmarks/v1/comparison/large.json) | 落日孤城一望中，长江万里泻清风。<br>楼台出没身今老，歌舞飞鸣酒一中。<br>千古兴亡多感慨，四时人物尽英雄。<br>凭栏不觉添愁思，下却斜阳待晚鸿。 |
| [xl](../benchmarks/v1/comparison/xl.json) | 落日江天惨暮烟，长江不尽客帆悬。<br>一生怀抱向谁说，千里交游空自怜。<br>云冷碧山秋水阔，风高黄叶晚天连。<br>西楼北望关河路，遥想清吟落酒边。 |
| [xxl](../benchmarks/v1/comparison/xxl.json) | 落日孤城半倚阑，长江万里水云宽。<br>楼台南北分疆阔，星斗东西拱极寒。<br>客路风尘迷故国，乡关心绪泣离鸾。<br>归舟不得同游赏，更上危楼一倚栏。 |
| [max](../benchmarks/v1/comparison/max.json) | 落日衔山云木愁，长江渺渺水悠悠。<br>一声铁笛夜何处，万里青天人倚楼。<br>明月清风消不断，白头旧事往来休。<br>年华流转无人问，只有江南江上秋。 |

[回到目录](#同题诗集)
