// SPDX-License-Identifier: GPL-2.0
/*
 * dross-i8042-mmio.c -- Native Linux serio driver for Stage-2 CMS i8042 MMIO bridge
 *                       on Sony VAIO PCG-C1MSX (TM5800 native RV32 Linux).
 *
 * Bridges Stage-2's 256-entry CMS PS/2 FIFO (0x10001000: +0=port 0x60 data,
 * +4=port 0x64 status, PLIC IRQ 12) directly into standard Linux `atkbd`
 * (keyboard, SERIO_8042_XL) and `psmouse` (pointing stick, SERIO_8042) with
 * zero userspace polling.
 */
#include <linux/delay.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/serio.h>
#include <linux/spinlock.h>

#define I8042_REG_DATA   0x00
#define I8042_REG_STATUS 0x04

#define I8042_STR_OBF    0x01
#define I8042_STR_IBF    0x02
#define I8042_STR_AUX    0x20
#define I8042_STR_TOUT   0x40
#define I8042_STR_PARITY 0x80

#define I8042_CMD_AUX_SEND 0xD4

struct dross_i8042 {
	void __iomem *base;
	int irq;
	spinlock_t lock;
	struct serio *kbd;
	struct serio *aux;
};

static int dross_i8042_wait_ibf(struct dross_i8042 *priv)
{
	int i;

	for (i = 0; i < 10000; i++) {
		if (!(readl(priv->base + I8042_REG_STATUS) & I8042_STR_IBF))
			return 0;
		udelay(5);
	}
	return -ETIMEDOUT;
}

static int dross_i8042_kbd_write(struct serio *serio, unsigned char val)
{
	struct dross_i8042 *priv = serio->port_data;
	unsigned long flags;
	int ret;

	spin_lock_irqsave(&priv->lock, flags);
	ret = dross_i8042_wait_ibf(priv);
	if (!ret)
		writel(val, priv->base + I8042_REG_DATA);
	spin_unlock_irqrestore(&priv->lock, flags);
	return ret;
}

static int dross_i8042_aux_write(struct serio *serio, unsigned char val)
{
	struct dross_i8042 *priv = serio->port_data;
	unsigned long flags;
	int ret;

	spin_lock_irqsave(&priv->lock, flags);
	ret = dross_i8042_wait_ibf(priv);
	if (!ret) {
		writel(I8042_CMD_AUX_SEND, priv->base + I8042_REG_STATUS);
		ret = dross_i8042_wait_ibf(priv);
		if (!ret)
			writel(val, priv->base + I8042_REG_DATA);
	}
	spin_unlock_irqrestore(&priv->lock, flags);
	return ret;
}

static irqreturn_t dross_i8042_irq(int irq, void *dev_id)
{
	struct dross_i8042 *priv = dev_id;
	unsigned long flags;
	int count = 0;

	while (count < 256) {
		u32 st, data;
		unsigned int dfl = 0;
		struct serio *port;

		spin_lock_irqsave(&priv->lock, flags);
		st = readl(priv->base + I8042_REG_STATUS);
		if (!(st & I8042_STR_OBF)) {
			spin_unlock_irqrestore(&priv->lock, flags);
			break;
		}
		data = readl(priv->base + I8042_REG_DATA) & 0xFF;
		spin_unlock_irqrestore(&priv->lock, flags);

		if (st & I8042_STR_PARITY)
			dfl |= SERIO_PARITY;
		if (st & I8042_STR_TOUT)
			dfl |= SERIO_TIMEOUT;

		port = (st & I8042_STR_AUX) ? priv->aux : priv->kbd;
		if (port)
			serio_interrupt(port, (unsigned char)data, dfl);
		count++;
	}

	return count ? IRQ_HANDLED : IRQ_NONE;
}

static struct serio *dross_i8042_alloc_port(struct device *dev,
					    struct dross_i8042 *priv,
					    bool is_aux)
{
	struct serio *s = kzalloc(sizeof(*s), GFP_KERNEL);

	if (!s)
		return NULL;

	s->id.type = is_aux ? SERIO_8042 : SERIO_8042_XL;
	s->write = is_aux ? dross_i8042_aux_write : dross_i8042_kbd_write;
	s->port_data = priv;
	s->dev.parent = dev;
	strscpy(s->name, is_aux ? "VAIO i8042 AUX" : "VAIO i8042 KBD", sizeof(s->name));
	strscpy(s->phys, is_aux ? "dross-i8042/serio1" : "dross-i8042/serio0", sizeof(s->phys));
	return s;
}

static int dross_i8042_probe(struct platform_device *pdev)
{
	struct dross_i8042 *priv;
	int ret, i;

	priv = devm_kzalloc(&pdev->dev, sizeof(*priv), GFP_KERNEL);
	if (!priv)
		return -ENOMEM;

	spin_lock_init(&priv->lock);
	priv->base = devm_platform_ioremap_resource(pdev, 0);
	if (IS_ERR(priv->base))
		return PTR_ERR(priv->base);

	priv->irq = platform_get_irq(pdev, 0);
	if (priv->irq < 0)
		return priv->irq;

	/* Drain any stale boot bytes before registering serio ports */
	for (i = 0; i < 256; i++) {
		if (!(readl(priv->base + I8042_REG_STATUS) & I8042_STR_OBF))
			break;
		(void)readl(priv->base + I8042_REG_DATA);
	}

	priv->kbd = dross_i8042_alloc_port(&pdev->dev, priv, false);
	priv->aux = dross_i8042_alloc_port(&pdev->dev, priv, true);
	if (!priv->kbd || !priv->aux) {
		kfree(priv->kbd);
		kfree(priv->aux);
		return -ENOMEM;
	}

	platform_set_drvdata(pdev, priv);

	ret = devm_request_irq(&pdev->dev, priv->irq, dross_i8042_irq,
			       IRQF_SHARED, dev_name(&pdev->dev), priv);
	if (ret) {
		kfree(priv->kbd);
		kfree(priv->aux);
		return ret;
	}

	serio_register_port(priv->kbd);
	serio_register_port(priv->aux);
	dev_info(&pdev->dev, "registered native MMIO i8042 KBD+AUX serio on IRQ %d\n",
		 priv->irq);
	return 0;
}

static void dross_i8042_remove(struct platform_device *pdev)
{
	struct dross_i8042 *priv = platform_get_drvdata(pdev);

	if (priv->aux)
		serio_unregister_port(priv->aux);
	if (priv->kbd)
		serio_unregister_port(priv->kbd);
}

static const struct of_device_id dross_i8042_of_match[] = {
	{ .compatible = "dross,i8042-mmio" },
	{ }
};
MODULE_DEVICE_TABLE(of, dross_i8042_of_match);

static struct platform_driver dross_i8042_driver = {
	.probe = dross_i8042_probe,
	.remove = dross_i8042_remove,
	.driver = {
		.name = "dross-i8042-mmio",
		.of_match_table = dross_i8042_of_match,
	},
};
module_platform_driver(dross_i8042_driver);

MODULE_DESCRIPTION("Native MMIO i8042 serio driver for Sony VAIO TM5800 RV32");
MODULE_LICENSE("GPL");
