#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv5 + DeepSORT GUI  Open Source Edition

"""

import sys
import os
import warnings

# Ignore some warnings
warnings.filterwarnings('ignore')

def check_environment():
    """check environment configuration"""
    print("checking environment configuration...")
    
    # CheckPyQt5
    try:
        import PyQt5
        print("✅ have dowloaded PyQt5 ")
    except ImportError:
        print("❌ PyQt5 hasn't been downloaded, now installing it...")
        os.system("pip install PyQt5")
        try:
            import PyQt5
            print("✅ PyQt5 successfully installed")
        except ImportError:
            print("❌ PyQt5 fail to install")
            return False
    
    # 检查其他依赖
    required_packages = ['cv2', 'torch', 'numpy', 'imutils']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} 未安装")
    
    if missing_packages:
        print(f"Now installing the missing pkg: {', '.join(missing_packages)}")
        for package in missing_packages:
            if package == 'cv2':
                os.system("pip install opencv-python")
            else:
                os.system(f"pip install {package}")
    
    return True

def main():
    """main function to launch the GUI"""
    print("=" * 50)
    print("YOLOv5 + DeepSORT ")
    print("=" * 50)
    
    # check env
    if not check_environment():
        print("环境检查失败，请手动安装依赖包")
        input("按回车键退出...")
        return
    
    # check model file
    if not os.path.exists('weights/yolov5s.pt'):
        print("⚠️ 警告: 未找到模型文件 weights/yolov5s.pt")
        print("请确保模型文件已下载到 weights/ 目录下")
        print("您可以下载预训练模型或训练自己的模型")
    
    # check video file
    if not os.path.exists('1000319455-1-192.mp4'):
        print("⚠️ 提示: 未找到示例视频文件 1000319455-1-192.mp4")
        print("您可以通过界面选择其他视频文件")
    
    print("\n正在启动图形界面...")
    
    try:
        # Import and launch GUI
        from main_gui import YOLOv5DeepSORTGUI
        from PyQt5.QtWidgets import QApplication
        
        app = QApplication(sys.argv)
        
        # set application info
        app.setApplicationName("YOLOv5 + DeepSORT Detection System")
        app.setApplicationVersion("1.0")
        
        # create main window
        window = YOLOv5DeepSORTGUI()
        window.show()
        
        print("✅ Successfully launched the GUI")
        
        # run this app
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"❌ fail to open: {str(e)}")
        print("wrong info:")
        import traceback
        traceback.print_exc()
        input("leave by enter...")

if __name__ == "__main__":
    main()