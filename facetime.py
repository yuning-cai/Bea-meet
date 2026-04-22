import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np


class FaceLandmarkerDetector:
    def __init__(self, model_path='face_landmarker.task'):
        """
        初始化 FaceLandmarker
        """
        # 1. 配置基础选项：指定模型文件路径
        base_options = python.BaseOptions(model_asset_path=model_path)

        # 2. 配置 FaceLandmarker 专用选项
        # output_face_blendshapes=True: 输出表情系数（用于表情识别）
        # output_facial_transformation_matrixes=True: 输出变换矩阵（用于3D姿态估计）
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1  # 最多检测人脸数量
        )

        # 3. 创建检测器实例
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def draw_landmarks(self, image, detection_result):
        """
        在图像上绘制关键点、网格和轮廓
        """
        # 获取人脸关键点列表
        face_landmarks_list = detection_result.face_landmarks

        # 如果没有检测到人脸，直接返回原图
        if not face_landmarks_list:
            return image

        annotated_image = np.copy(image)

        # 遍历每一张检测到的人脸（这里我们限制了 num_faces=1，所以通常只有一个）
        for face_landmarks in face_landmarks_list:
            # --- 绘制部分 ---
            # MediaPipe 提供了三种主要的连接方式）

            # 1. 绘制全脸网格 (Tesselation) - 密密麻麻的三角形网格
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                connection_drawing_spec=mp.tasks.vision.drawing_styles.get_default_face_mesh_tesselation_style()
            )

            # 2. 绘制面部轮廓 (Contours) - 眼睛、眉毛、嘴唇、脸型的轮廓线
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                connection_drawing_spec=mp.tasks.vision.drawing_styles.get_default_face_mesh_contours_style()
            )

            # 3. 绘制虹膜 (Iris) - 眼球瞳孔位置
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                connection_drawing_spec=mp.tasks.vision.drawing_styles.get_default_face_mesh_iris_connections_style()
            )
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                connection_drawing_spec=mp.tasks.vision.drawing_styles.get_default_face_mesh_iris_connections_style()
            )

        return annotated_image

    def process_frame(self, frame):
        """
        处理单帧图像
        """
        # 1. 颜色空间转换：OpenCV 读取的是 BGR，MediaPipe 需要 RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. 将图像转换为 MediaPipe 的 Image 对象
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # 3. 执行检测
        detection_result = self.detector.detect(mp_image)

        # 4. 绘制结果
        annotated_frame = self.draw_landmarks(rgb_frame, detection_result)

        # 5. 转回 BGR 供 OpenCV 显示
        return cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)


# --- 主程序入口 ---
def main():
    # 初始化检测器（确保 face_landmarker.task 文件在当前目录）
    try:
        detector = FaceLandmarkerDetector()
    except RuntimeError as e:
        print(f"初始化失败，请检查模型文件是否存在：{e}")
        return

    # 打开摄像头 (0 代表默认摄像头)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("按 'q' 键退出...")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("无法读取摄像头画面")
            break

        # 处理帧并获取结果
        result_frame = detector.process_frame(frame)

        # 显示结果
        cv2.imshow('MediaPipe Face Landmarker (New API)', result_frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()