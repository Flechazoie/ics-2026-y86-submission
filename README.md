# Y86-64 顺序 CPU 模拟器

基于[复旦 ICS Python 模板](https://github.com/ICS-26Fall-FDU/PJ-Y86-Simulator-py)，实现取指、译码、执行、访存、写回和更新 PC 六个阶段。

在仓库根目录依次运行课程评分器、补充测试和控制流演示。

```shell
python test.py --bin "python cpu.py"
python -m unittest discover -s tests
python demo.py --mode flow
```

演示程序 `abs-asum-cmov.yo` 计算四个数的绝对值之和，结果保存在 `%rax`。
