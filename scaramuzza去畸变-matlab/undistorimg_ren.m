function perspective_im=undistorimg_ren(dimg,instriction)

dimg=double(dimg);
[h,w,nCh ]=size(dimg);

cx=instriction.DistortionCenter(1);
cy=instriction.DistortionCenter(2);
k0=instriction.MappingCoefficients(1);
k1=instriction.MappingCoefficients(2);
k2=instriction.MappingCoefficients(3);
k3=instriction.MappingCoefficients(4);
scale=instriction.StretchMatrix(1,1);


fov=170;
[u_points_undistort,v_points_undistort]=meshgrid(1:w,1:h);
uv_points_undistort=[u_points_undistort(:),v_points_undistort(:)];
f=max(h,w)./(2*tand(fov./2));
X=uv_points_undistort(:,1)-w/2;
Y=uv_points_undistort(:,2)-h/2;
Z=f*ones(length(uv_points_undistort(:,1)),1)
world_points=[X,Y,Z];




obj.taylor_coefficient=[k0,0,k1,k2,k3];
obj.distortion_center=[cx,cy];
obj.inverse_poly=[];
inv_coefficient=findPolyInv(obj);

theta = computeTheta(world_points);

rho=polyval(inv_coefficient,theta);
perspective_radius=sqrt(world_points(:,1).^2+world_points(:,2).^2);
ind=find(perspective_radius==0);
if ~isempty(ind)
    perspective_radius(ind)=eps('double');
end

% image_points_x=(world_points(:,1)./perspective_radius).*rho;
% image_points_y=(world_points(:,2)./perspective_radius).*rho;

image_points_x=(rho./perspective_radius).*world_points(:,1);
image_points_y=(rho./perspective_radius).*world_points(:,2);

image_points_x=image_points_x+cx;
image_points_y=image_points_y+cy;

uv_fisheye_points=[image_points_x,image_points_y];
mask_1=(uv_fisheye_points(:,1)>=1)&(uv_fisheye_points(:,1)<=w);
mask_2=(uv_fisheye_points(:,2)>=1)&(uv_fisheye_points(:,2)<=h);
mask=mask_1 & mask_2;

valid_persp_u=uv_points_undistort(mask,1);
valid_persp_v=uv_points_undistort(mask,2);
valid_fisheye_u=uv_fisheye_points(mask,1);
valid_fisheye_v=uv_fisheye_points(mask,2);
valid_fisheye_u=uint32(valid_fisheye_u);
valid_fisheye_v=uint32(valid_fisheye_v);

perspective_im=zeros(size(dimg));
persp_idx=sub2ind(size(perspective_im),repmat(valid_persp_v,1),repmat(valid_persp_u,1));
fisheye_idx=sub2ind(size(dimg),repmat(valid_fisheye_v,1),repmat(valid_fisheye_u,1));

perspective_im(persp_idx)=dimg(fisheye_idx);
perspective_im=perspective_im./255;
imshow(perspective_im);



end



function inv_coefficient=findPolyInv(obj, nb_sample, sample_ratio, max_degree_inverse_poly)
    % 寻找逆函数的近似值，新函数运算速度更快
    % 默认参数设置
    if nargin < 2 || isempty(nb_sample)
        nb_sample = 100;
    end
    if nargin < 3 || isempty(sample_ratio)
        sample_ratio = 0.9;
    end
    if nargin < 4 || isempty(max_degree_inverse_poly)
        max_degree_inverse_poly = 25;
    end
    
    % 参数检查
    if isempty(obj.taylor_coefficient) || isempty(obj.distortion_center)
        error('Fisheye参数为空。首先需要指定或加载相机参数。');
    end
    
    if sample_ratio < 0 || sample_ratio > 1
        error(['sample_ratio必须在0到1之间。不允许sample_ratio=', num2str(sample_ratio)]);
    end
    
    fprintf('开始寻找逆函数的近似...\n');
    
    % 生成theta采样点
    theta = linspace(0, pi * sample_ratio, nb_sample);
    rho = zeros(1, nb_sample);
    
    % 计算每个theta对应的rho值
    for i = 1:nb_sample
        taylor_tmp = flip(obj.taylor_coefficient);
        taylor_tmp(end-1) = taylor_tmp(end-1) - tan(pi/2 - theta(i));
        roots_val = roots(taylor_tmp);
        
        % 筛选正实根
        roots_real = real(roots_val(imag(roots_val) == 0 & real(roots_val) > 0));
        
        if isempty(roots_real)
            rho(i) = NaN;
        else
            rho(i) = min(roots_real);
        end
    end
    
    % 多项式拟合寻找逆函数
    max_error = Inf;
    deg = 1;
    inv_coefficient = [];
    
    % 重复直到重投影误差小于0.01像素或达到最大阶数
    while (max_error > 0.01) && (deg < max_degree_inverse_poly)
        inv_coefficient = polyfit(theta, rho, deg);
        rho_inv = polyval(inv_coefficient, theta);
        max_error = max(abs(rho - rho_inv));
        deg = deg + 1;
    end
    
    % 显示结果
    fprintf('多项式拟合成功完成。\n');
    fprintf('重投影误差: %.4f\n', max_error);
    fprintf('重投影多项式阶数: %d\n', deg);
    fprintf('逆系数: '); disp(inv_coefficient);
    
    % 保存逆多项式系数
%     obj.inverse_poly = inv_coefficient;
end
    

function theta = computeTheta(world_points)
    % 归一化3D点（单位化）
    % 计算每个点的模长
    norms = sqrt(sum(world_points.^2, 2));
    % 避免除零（处理原点）
    norms(norms == 0) = eps('double');
    % 归一化（每个点除以自身模长）
    world_points_normalized = world_points ./ norms;
    
    % 计算与z轴的夹角theta（弧度）
    % 取归一化后点的z分量（第三列），计算反余弦
    theta = acos(world_points_normalized(:, 3));
end