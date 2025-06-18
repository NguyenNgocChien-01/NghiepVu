from django import template

register = template.Library()

@register.filter
def vnd(value):
    try:
        return "{:,.0f} ₫".format(float(value)).replace(",", ".")
    except:
        return "0 00₫"