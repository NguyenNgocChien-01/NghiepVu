from django.db import models
from django.utils import timezone
from datetime import date, time

# Create your models here.
from django.db import models
from django.utils import timezone
from datetime import date, time

class KhachHang(models.Model):
    hoTen = models.CharField(max_length=100)
    sodienthoai = models.CharField(max_length=12)
    email = models.EmailField()
    diachi = models.TextField(max_length=2000)
    # Sửa lỗi: dùng date thay vì timezone.now cho ngày sinh
    namsinh = models.DateField(default=date.today)

    def __str__(self):
        return self.hoTen

class DiaDiem(models.Model):
    tenDiaDiem = models.CharField(max_length=1000)
    diaChi = models.TextField(max_length=1000)
    moTa = models.TextField(max_length=2000)

    def __str__(self):
        return self.tenDiaDiem

class HoatDong(models.Model):
    tenHoatDong = models.CharField(max_length=100)

    def __str__(self):
        return self.tenHoatDong

class NhaHang(models.Model):
    tenNhaHang = models.CharField(max_length=500)
    diaChi = models.CharField(max_length=500)
    giaMonAn = models.FloatField()
    diaDiem = models.ForeignKey(DiaDiem, on_delete=models.CASCADE, related_name='nhahang_diadiem')

    def __str__(self):
        return self.tenNhaHang

class KhachSan(models.Model):
    tenKhachSan = models.CharField(max_length=500)
    diaChi = models.CharField(max_length=500)
    giaPhong = models.FloatField()
    diaDiem = models.ForeignKey(DiaDiem, on_delete=models.CASCADE, related_name='khachsan_diadiem')

    def __str__(self):
        return self.tenKhachSan

class KhuVuiChoi(models.Model):
    tenVuiChoi = models.CharField(max_length=500)
    diaChi = models.CharField(max_length=500)
    giaVe = models.FloatField()
    diaDiem = models.ForeignKey(DiaDiem, on_delete=models.CASCADE, related_name='kvuichoi_diadiem')

    def __str__(self):
        return self.tenVuiChoi
    
class LichTrinh(models.Model):
    tenLichTrinh = models.CharField(max_length=1000)
    # Sửa lỗi: dùng date.today thay vì timezone.now cho ngày đi
    ngayDi = models.DateField(default=date.today)
    ngayVe = models.DateField()
    nganSach = models.FloatField()
    sl_nguoilon = models.IntegerField()
    sl_treem = models.IntegerField()
    # Sửa lỗi: dùng DateTimeField thay vì TimeField cho ngày tạo
    ngayTao = models.DateTimeField(default=timezone.now)
    diaDiem = models.ForeignKey(DiaDiem, on_delete=models.CASCADE, related_name='lichtrinh_diadiem')

    def __str__(self):
        return self.tenLichTrinh
    
class PhanHoi(models.Model):
    lichTrinh = models.ForeignKey(LichTrinh, on_delete=models.CASCADE, related_name='lichtrinh_phanhoi')
    # Sửa lỗi nghiêm trọng: tham chiếu đến KhachHang thay vì LichTrinh
    khachHang = models.ForeignKey(KhachHang, on_delete=models.CASCADE, related_name='khachhang_phanhoi')
    noiDung = models.TextField(max_length=2000)
    # Sửa lỗi: dùng DateTimeField thay vì TimeField cho thời gian phản hồi
    thoiGianPhanHoi = models.DateTimeField(default=timezone.now)

    def __str__(self):
        return self.noiDung
    
class ChiTietLichTrinh(models.Model):
    lichTrinh = models.ForeignKey(LichTrinh, on_delete=models.CASCADE, related_name='lichtrinh_chitiet')
    # Sửa lỗi: hoaDong -> hoatDong
    hoatDong = models.ForeignKey(HoatDong, on_delete=models.CASCADE, related_name='hoatdong_chitiet')
    khachSan = models.ForeignKey(KhachSan, on_delete=models.CASCADE, related_name='khachsan_chitiet', null=True, blank=True)
    nhaHang = models.ForeignKey(NhaHang, on_delete=models.CASCADE, related_name='nhahang_chitiet', null=True, blank=True)
    khuVuiChoi = models.ForeignKey(KhuVuiChoi, on_delete=models.CASCADE, related_name='kvuichoi_chitiet', null=True, blank=True)
    # Sửa lỗi: dùng DateField cho ngày
    ngay = models.DateField()
    thoigianBatDau = models.TimeField()
    thoigianKetThuc = models.TimeField()

    def __str__(self):
        return f"{self.lichTrinh.tenLichTrinh} - {self.hoatDong.tenHoatDong}"