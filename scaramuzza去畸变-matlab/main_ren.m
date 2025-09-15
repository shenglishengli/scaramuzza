PictureInput_Dir='D:\matlab\ALF03-tmp20250814配置阈值&取消writeid\AmicroLineLaserCalibration_ALF03\fr_output\img_calc\';
% PictureInput_Dir='D:\matlab\data\02data\A01B250716000089NG5\';
Module_intrinsic_file = dir([PictureInput_Dir,'Front_Module_Info']);
if(~isempty(Module_intrinsic_file))
    file = fopen([PictureInput_Dir,Module_intrinsic_file.name]);
    Module_intrinsics = fread(file,'single');
    %根据文件大小判断是正面还是侧面模组参数：
    if(length(Module_intrinsics) == 28)
        laser_p = Module_intrinsics(2:10)';
        camera_p = Module_intrinsics(20:26)';
    elseif(length(Module_intrinsics) == 19)
        laser_p = Module_intrinsics(2:10)';
        camera_p = Module_intrinsics(11:17)';
    end
    fclose(file);
end
ImageSize=[320,800];
distortionCenter = [camera_p(1) camera_p(2)];
mappingCoeffs = [camera_p(3) camera_p(5) camera_p(6) camera_p(7)];%
fisheye_intrinsics = fisheyeIntrinsics(mappingCoeffs,ImageSize,distortionCenter);
module_info.cam_para = fisheye_intrinsics;
% module_info.laser_para = [fitresult3.p00,fitresult3.p10,fitresult3.p01,0,0,0,0,theta3,Y3];
module_info.laser_para = laser_p;


PictureInput='D:\matlab\ALF03-tmp20250814配置阈值&取消writeid\AmicroLineLaserCalibration_ALF03\fr_output\img_calc\102mm\pic2_in_2.png';
cblaserimg=imread(PictureInput);
uimg=undistorimg_ren(cblaserimg,fisheye_intrinsics);