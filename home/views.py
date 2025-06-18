from django.shortcuts import get_object_or_404, redirect, render
from django.http import HttpResponse
from .models import DiaDiem, NhaHang, KhachHang, KhachSan, KhuVuiChoi
from django.db.models import Q

def index(request):
    return render(request,"admin_pages/index.html")
def trangchu(request):
    return render(request,'admin_pages/trangchu.html')

## Dia diem
def list_DiaDiem(request):
    diadiems = DiaDiem.objects.all()
    return render(request, 'admin_pages/diadiem/list_diadiem.html', {'diadiems': diadiems})

def add_DiaDiem(request):
    if request.method == 'POST':
        ten_dia_diem = request.POST.get('tenDiaDiem')
        dia_chi = request.POST.get('diaChi')
        mo_ta = request.POST.get('moTa')

        if ten_dia_diem:  # Kiểm tra tên địa điểm
            DiaDiem.objects.create(
                tenDiaDiem=ten_dia_diem,
                diaChi=dia_chi,
                moTa=mo_ta
            )
            return redirect('list_diadiem')  # Chuyển hướng về danh sách
        else:
            # Trả về thông báo lỗi (hoặc xử lý trong template)
            return render(request, 'admin_pages/diadiem/list_diadiem.html', {
                'diadiems': DiaDiem.objects.all(),
                'error': 'Tên địa điểm là bắt buộc!'
            })
    return redirect('list_diadiem')  # Nếu không phải POST, quay lại danh sách

def delete_DiaDiem(request, id):
    diadiem = get_object_or_404(DiaDiem, id=id)
    # diadiem.delete()
    return redirect('list_diadiem') 

def edit_DiaDiem(request, id):
    dia_diem = get_object_or_404(DiaDiem, pk=id)

    if request.method == 'POST':
        dia_diem.tenDiaDiem = request.POST.get('tenDiaDiem')
        dia_diem.diaChi = request.POST.get('diaChi')
        dia_diem.moTa = request.POST.get('moTa')
        dia_diem.save()
        return redirect('list_diadiem') # chuyển hướng về trang danh sách

    return redirect('list_diadiem') 

def search_DiaDiem(request):
    keyword = request.GET.get('keyword', '')
    results = DiaDiem.objects.filter(tenDiaDiem__icontains=keyword)
    return render(request,  'admin_pages/diadiem/list_diadiem.html', {'diadiems': results, 'keyword': keyword})

# Nha Hang
def list_NhaHang(request):
    if  request.GET.get('keyword', ''):
         keyword = request.GET.get('keyword', '')
         nhahangs = NhaHang.objects.filter(
        Q(tenNhaHang__icontains=keyword) | Q(diaChi__icontains=keyword)
    )
    else:
        nhahangs = NhaHang.objects.all()

    diadiems = DiaDiem.objects.all()
    return render(
        request, 
        'admin_pages/nhahang/list_nhahang.html', 
        {'nhahangs': nhahangs, 'diadiems': diadiems, 'keyword':keyword},
          )

def add_NhaHang(request):
   if request.method == 'POST':
        ten = request.POST.get('tenNhaHang')
        dia_chi = request.POST.get('diaChi')
        gia = request.POST.get('giaMonAn')
        diadiem_id=request.POST.get('diaDiem')
        
        diadiem = DiaDiem.objects.get(pk=diadiem_id)
       
        NhaHang.objects.create(
                tenNhaHang=ten,
                diaChi=dia_chi,
                giaMonAn=gia,
                diaDiem = diadiem
            )
        
        return redirect('list_nhahang')  # Chuyển hướng về danh sách
    

def delete_NhaHang(request, id):
    nhahang = get_object_or_404(NhaHang, pk=id)
    # nhahang.delete()
    return redirect('list_nhahang') 

def edit_NhaHang(request, id):
    nhahang = get_object_or_404(NhaHang, pk=id)

    if request.method == 'POST':
        nhahang.tenNhaHang = request.POST.get('tenNhaHang')
        nhahang.diaChi = request.POST.get('diaChi')
        nhahang.giaMonAn = request.POST.get('giaMonAn')

        diadiem_id=request.POST.get('diaDiem')
        diadiem = DiaDiem.objects.get(pk=diadiem_id)

        nhahang.diaDiem = diadiem

        nhahang.save()
    return redirect('list_nhahang') 

# Khach San 


def list_KhachSan(request):
    if  request.GET.get('keyword', ''):
         keyword = request.GET.get('keyword', '')
         khachsans = KhachSan.objects.filter(
        Q(tenKhachSan__icontains=keyword) | Q(diaChi__icontains=keyword)
    )
    else: 
        khachsans = KhachSan.objects.all()

    diadiems = DiaDiem.objects.all()
    return render(
        request, 
        'admin_pages/khachsan/list_khachsan.html', 
        {'khachsans': khachsans, 'diadiems': diadiems, 'keyword':keyword},
          )

def add_KhachSan(request):
   if request.method == 'POST':
        ten = request.POST.get('tenKhachSan')
        dia_chi = request.POST.get('diaChi')
        gia = request.POST.get('giaMonAn')
        diadiem_id=request.POST.get('diaDiem')
        
        diadiem = DiaDiem.objects.get(pk=diadiem_id)
       
        KhachSan.objects.create(
                tenKhachSan=ten,
                diaChi=dia_chi,
                giaMonAn=gia,
                diaDiem = diadiem
            )
        
        return redirect('list_khachsan')  # Chuyển hướng về danh sách
    

def delete_KhachSan(request, id):
    khachsan = get_object_or_404(KhachSan, pk=id)
    # khachsan.delete()
    return redirect('list_khachsan') 

def edit_KhachSan(request, id):
    khachsan = get_object_or_404(KhachSan, pk=id)

    if request.method == 'POST':
        khachsan.tenKhachSan = request.POST.get('tenKhachSan')
        khachsan.diaChi = request.POST.get('diaChi')
        khachsan.giaMonAn = request.POST.get('giaMonAn')

        diadiem_id=request.POST.get('diaDiem')
        diadiem = DiaDiem.objects.get(pk=diadiem_id)

        khachsan.diaDiem = diadiem

        khachsan.save()
    return redirect('list_khachsan') 

# Khu vui chơi
def list_KhuVuiChoi(request):
    if  request.GET.get('keyword', ''):
         keyword = request.GET.get('keyword', '')
         kvcs = KhuVuiChoi.objects.filter(
        Q(tenVuiChoi__icontains=keyword) | Q(diaChi__icontains=keyword)
    )
    else: 
        keyword = ""
        kvcs = KhuVuiChoi.objects.all()

    diadiems = DiaDiem.objects.all()
    return render(
        request, 
        'admin_pages/khuvuichoi/list_kvc.html', 
        {'kvcs': kvcs, 'diadiems': diadiems, 'keyword':keyword},
          )

def add_KhuVuiChoi(request):
   if request.method == 'POST':
        ten = request.POST.get('tenKhuVuiChoi')
        dia_chi = request.POST.get('diaChi')
        gia = request.POST.get('giaVe')
        diadiem_id=request.POST.get('diaDiem')
        
        diadiem = DiaDiem.objects.get(pk=diadiem_id)
       
        KhuVuiChoi.objects.create(
                tenVuiChoi=ten,
                diaChi=dia_chi,
                giaVe=gia,
                diaDiem = diadiem
            )
        
        return redirect('list_kvc')  # Chuyển hướng về danh sách
    

def delete_KhuVuiChoi(request, id):
    kvc = get_object_or_404(KhuVuiChoi, pk=id)
    # kvc.delete()
    return redirect('list_kvc') 

def edit_KhuVuiChoi(request, id):
    kvc = get_object_or_404(KhuVuiChoi, pk=id)

    if request.method == 'POST':
        kvc.tenVuiChoi = request.POST.get('tenKhuVuiChoi')
        kvc.diaChi = request.POST.get('diaChi')
        kvc.giaVe = request.POST.get('giaVe')

        diadiem_id=request.POST.get('diaDiem')
        diadiem = DiaDiem.objects.get(pk=diadiem_id)

        kvc.diaDiem = diadiem

        kvc.save()
    return redirect('list_kvc') 