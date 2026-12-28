"""CLI dispatch only. No default training or test-set access."""
import runpy
import sys


def main():
    allowed = ("check","train","evaluate","copy","data")
    if len(sys.argv)==1 or sys.argv[1] in ("-h","--help"):
        print("""RS-WaterNet
  run.cmd check       检查环境、数据划分、模型前向和 DCT 回读，不训练
  run.cmd train       预检、测速、正式训练，需指定模式与运行名称
  run.cmd evaluate    验证集扫描、消融、冻结及测试
  run.cmd copy        本地分发与核验
  run.cmd data        从文件名建立新数据索引（已有索引不会覆盖）
子命令后加 --help 查看参数。""")
        return
    command = sys.argv.pop(1)
    if command not in allowed:
        raise SystemExit(f"未知子命令 {command}")
    runpy.run_module("rswater."+command,run_name="__main__",alter_sys=True)


if __name__=="__main__":
    main()
