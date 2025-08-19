#!/bin/bash

# Qwen3-14B模型增强版数据预处理启动脚本
# 针对6万个MD文件优化

echo "🚀 开始Qwen3-14B模型增强版数据预处理..."
echo "🧠 模型路径: /root/autodl-tmp/models/Qwen3-14B"
echo "📁 处理目录: /root/autodl-tmp/md"
echo "📊 预计文件数: ~60,000"
echo "⏱️  预计耗时: 12-20小时 (14B模型需要更多时间)"

 # 检查模型文件是否存在
if [ ! -d "/root/autodl-tmp/models/Qwen3-14B" ]; then
    echo "❌ 错误: 模型目录不存在 /root/autodl-tmp/models/Qwen3-14B"
    echo "请确认模型文件已正确下载到指定目录"
    exit 1
fi

# 检查关键模型文件
if [ ! -f "/root/autodl-tmp/models/Qwen3-14B/config.json" ]; then
    echo "❌ 错误: 缺少模型配置文件 config.json"
    exit 1
fi


echo "🚀 开始模型增强版数据预处理..."
echo "📁 处理目录: /root/autodl-tmp/md"
echo "📊 预计文件数: ~60,000"
echo "⏱️  预计耗时: 12-20小时 (14B模型需要更多时间)"

# 设置环境变量
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=./hf_cache
export TRANSFORMERS_CACHE=./model_cache
export CUDA_VISIBLE_DEVICES=0  # 如果有多GPU，可以指定使用哪个

# 创建必要目录
mkdir -p ./data
mkdir -p ./hf_cache
mkdir -p ./model_cache

# 检查Python环境
echo "🔍 检查Python环境..."
python --version
pip list | grep -E "(torch|transformers|sentence-transformers)"

# 监控脚本 - 后台运行
cat > monitor.py << 'EOF'
import time
import psutil
import json
from pathlib import Path

def monitor_progress():
    start_time = time.time()
    while True:
        try:
            # 检查处理进度
            data_dir = Path('./data')
            if data_dir.exists():
                batch_files = list(data_dir.glob('*.batch_*.json'))
                if batch_files:
                    print(f"📊 已处理批次: {len(batch_files)}")
                
                # 检查主文件
                main_file = data_dir / 'processed_data.json'
                if main_file.exists():
                    try:
                        with open(main_file, 'r') as f:
                            data = json.load(f)
                        print(f"✅ 已完成! 生成数据块: {len(data)}")
                        break
                    except:
                        pass
            
            # 系统资源监控
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            
            elapsed = time.time() - start_time
            hours = int(elapsed // 3600)
            minutes = int((elapsed % 3600) // 60)
            
            print(f"⏱️  运行时间: {hours:02d}:{minutes:02d} | CPU: {cpu_percent:.1f}% | 内存: {memory.percent:.1f}%")
            
            time.sleep(300)  # 每5分钟检查一次
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"监控出错: {e}")
            time.sleep(60)

if __name__ == "__main__":
    monitor_progress()
EOF

# 启动监控（后台）
echo "📊 启动进度监控..."
python monitor.py &
MONITOR_PID=$!

# 启动主处理程序
echo "🔄 开始处理文件..."
python optimized_preprocess.py 2>&1 | tee processing.log

# 停止监控
kill $MONITOR_PID 2>/dev/null

# 检查结果
if [ -f "./data/processed_data.json" ]; then
    echo "✅ 处理完成!"
    echo "📄 输出文件: ./data/processed_data.json"
    
    # 显示统计信息
    if [ -f "./data/processed_data.stats.json" ]; then
        echo "📊 处理统计:"
        python -c "
import json
with open('./data/processed_data.stats.json', 'r') as f:
    stats = json.load(f)
print(f'  总文件数: {stats.get(\"total_files\", \"未知\")}')
print(f'  成功处理: {stats.get(\"processed_files\", \"未知\")}')
print(f'  失败文件: {stats.get(\"error_files\", \"未知\")}')
print(f'  生成数据块: {stats.get(\"total_chunks\", \"未知\")}')
print(f'  平均每文件块数: {stats.get(\"average_chunks_per_file\", \"未知\"):.2f}')
print(f'  使用模型: {stats.get(\"use_model\", \"未知\")}')
"
    fi
    
    # 检查文件大小
    FILE_SIZE=$(du -h "./data/processed_data.json" | cut -f1)
    echo "📦 文件大小: $FILE_SIZE"
    
else
    echo "❌ 处理失败或未完成"
    echo "📋 请检查 processing.log 获取详细错误信息"
fi

echo "🏁 脚本执行完毕"