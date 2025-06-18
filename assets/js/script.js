'use strict';
document.querySelectorAll('.delete-diadiem').forEach(function(element) {
    element.addEventListener('click', function(event) {
        const diadiemName = this.closest('tr').querySelector('h6').textContent;
        if (!confirm(`Bạn có chắc chắn muốn xóa địa điểm "${diadiemName}" không?`)) {
            event.preventDefault();
        }
    });
});