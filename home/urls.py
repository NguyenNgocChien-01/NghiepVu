from django.contrib import admin
from django.urls import path, include
from .views import *

urlpatterns = [
    path('',trangchu, name='trangchu'),
    path('index/', index, name='index'),
    # Diaa Diem
    path('diadiem/', list_DiaDiem, name='list_diadiem'), 
    path('diadiem/add/', add_DiaDiem, name='add_diadiem'),
    path('diadiem/delete/<int:id>/', delete_DiaDiem, name='delete_diadiem'),
    path('diadiem/edit/<int:id>/', edit_DiaDiem, name='edit_diadiem'),
    path('diadiem/search',search_DiaDiem, name='search_diadiem'),
   # Nha Hang
    path('nhahang/', list_NhaHang, name='list_nhahang'),
    path('nhahang/add/', add_NhaHang, name='add_nhahang'),
    path('nhahang/delete/<int:id>/', delete_NhaHang, name='delete_nhahang'),
    path('nhahang/edit/<int:id>/',edit_NhaHang, name='edit_nhahang'),
    # Khach San
    path('khachsan/', list_KhachSan, name='list_khachsan'),
    path('khachsan/add/', add_KhachSan, name='add_khachsan'),
    path('khachsan/delete/<int:id>/', delete_KhachSan, name='delete_khachsan'),
    path('khachsan/edit/<int:id>/',edit_KhachSan, name='edit_khachsan'),
    # Khu vui choi
    path('kvc/', list_KhuVuiChoi, name='list_kvc'),
    path('kvc/add/', add_KhuVuiChoi, name='add_kvc'),
    path('kvc/delete/<int:id>/', delete_KhuVuiChoi, name='delete_kvc'),
    path('kvc/edit/<int:id>/',edit_KhuVuiChoi, name='edit_kvc'),
]